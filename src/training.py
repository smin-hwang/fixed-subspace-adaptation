"""Source-only fitting, probe-discard basis extraction, and separate evaluation."""
from __future__ import annotations
from collections import defaultdict
import copy, json, math, os
from pathlib import Path
from typing import Any
import torch
from torch import nn
from torch.utils.data import DataLoader
from src.config import NUM_CLASSES
from src.data import build_source_split, build_target_dataset, epoch_loaders
from src.gradients import collect_gradient_sufficient_statistics, gradient_bases, random_bases
from src.methods import AdapterClassifier, GradientProbe, reset_classifier
from src.models import build_backbone, resolve_attention_target_modules, C_RADIOV3_B_WEIGHTS_SHA256
from src.utils import digest, sha256, set_seed, worker_seed, write_json, save_checkpoint, load_checkpoint, adapted_state, restore_adapted_state

def _move_source_batch(batch, device):
    return (batch['image'].to(device), batch['label'].to(device), batch['domain'].to(device))

@torch.no_grad()
def evaluate_source(model: nn.Module, loader, *, device: torch.device, max_steps: int | None=None) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    domain_correct: dict[int, int] = defaultdict(int)
    domain_count: dict[int, int] = defaultdict(int)
    criterion = nn.CrossEntropyLoss(reduction='sum')
    for step, batch in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        images, labels, domains = _move_source_batch(batch, device)
        logits = model(images)
        loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)
        total_loss += float(loss.item())
        total_correct += int((predictions == labels).sum().item())
        total_count += int(labels.numel())
        for domain_id in domains.unique().tolist():
            mask = domains == int(domain_id)
            domain_correct[int(domain_id)] += int((predictions[mask] == labels[mask]).sum().item())
            domain_count[int(domain_id)] += int(mask.sum().item())
    if total_count == 0:
        raise RuntimeError('Source validation loader produced zero samples')
    domain_accuracy = {str(domain): domain_correct[domain] / domain_count[domain] for domain in sorted(domain_count)}
    return {
        'loss': total_loss / total_count,
        'accuracy': total_correct / total_count,
        'domain_macro_accuracy': sum(domain_accuracy.values()) / len(domain_accuracy),
        'num_samples': total_count,
        'domain_accuracy': domain_accuracy,
    }

class NumericalDivergence(RuntimeError):
    pass

def configure_optimizer(model, config, *, probe=False):
    c = config['training']
    head_lr = 0.01 if probe else float(c['classifier_lr'])
    adapter_lr = head_lr if probe else float(c['adapter_lr'])
    ordered = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not ordered:
        raise ValueError('No trainable parameters')
    if probe or adapter_lr == head_lr:
        groups = [p for _, p in ordered]
    else:
        head = {id(p) for p in model.classifier.parameters() if p.requires_grad}
        adapters = {id(p) for a in model.adapters.values() for p in a.parameters() if p.requires_grad}
        if head & adapters or {id(p) for _, p in ordered} != head | adapters:
            raise ValueError('Invalid trainable roles')
        groups = []
        last = None
        for _, p in ordered:
            role = 'classifier' if id(p) in head else 'adapter'
            if role != last:
                groups.append({'params': [], 'lr': head_lr if role == 'classifier' else adapter_lr})
                last = role
            groups[-1]['params'].append(p)
    optimizer = torch.optim.SGD(groups, lr=head_lr, momentum=0.9, weight_decay=0.0)
    flattened = [p for g in optimizer.param_groups for p in g['params']]
    if [id(p) for p in flattened] != [id(p) for _, p in ordered]:
        raise RuntimeError('Parameter ordering changed')
    return optimizer

def fit_source(model, config, train, val, *, epochs=None, probe=False, checkpoint=None, bases=None, split=None):
    c = config['training']
    seed = int(c['seed'])
    device = torch.device(c['device'])
    model.to(device)
    optimizer = configure_optimizer(model, config, probe=probe)
    epochs = int(epochs or c['epochs'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    stream = 10000 if probe else 50000
    set_seed(stream + seed)
    history = []
    best = -math.inf
    best_epoch = -1
    best_state = None
    bad = 0
    global_step = 0
    for epoch in range(epochs):
        if bad >= (10 if probe else int(c['patience'])):
            break
        policy = c['sampler']
        loaders = epoch_loaders(config, train, val, epoch, stream=stream, policy=policy, source_fingerprint=(split or {}).get('source_fingerprint', ''))
        if set(loaders) != {'train', 'source_val'}:
            raise RuntimeError('Non-source loader supplied')
        model.train()
        loss_sum = 0.0
        steps = 0
        seen = defaultdict(set)
        draws = defaultdict(int)
        lrs = [float(g['lr']) for g in optimizer.param_groups]
        for batch in loaders['train']:
            images, labels, domains = _move_source_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(images), labels)
            if not torch.isfinite(loss):
                raise NumericalDivergence('Non-finite source training loss')
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
            steps += 1
            global_step += 1
            for d, i in zip(batch['domain'].tolist(), batch['index'].tolist(), strict=True):
                seen[d].add(i)
                draws[d] += 1
        if not steps or steps != len(loaders['train']):
            raise RuntimeError('Incomplete source epoch')
        validation = evaluate_source(model, loaders['source_val'], device=device)
        score = float(validation['domain_macro_accuracy'])
        if not math.isfinite(score) or not math.isfinite(validation['loss']):
            raise NumericalDivergence('Non-finite source validation')
        counts = {d: train.domain_ids().count(d) for d in set(train.domain_ids())}
        coverage = {str(d): {'samples': n, 'draws': draws[d], 'unique': len(seen[d]), 'fraction': len(seen[d]) / n} for d, n in sorted(counts.items())}
        if policy == 'domain_balanced_full_coverage' and any((len(seen[d]) != n for d, n in counts.items())):
            raise RuntimeError('Incomplete full coverage')
        row = {
            'epoch': epoch,
            'global_step': global_step,
            'source_train_loss': loss_sum / steps,
            'source_validation': validation,
            'selection_value': score,
            'steps': steps,
            'learning_rates': lrs,
            'sampler': policy,
            'coverage': coverage,
        }
        history.append(row)
        if score > best:
            best = score
            best_epoch = epoch
            bad = 0
            best_state = adapted_state(model)
            if checkpoint is not None:
                save_checkpoint(checkpoint, model=model, config=config, epoch=epoch, global_step=global_step, score=score, optimizer=optimizer, scheduler=scheduler, bases=bases, split=split)
        else:
            bad += 1
        scheduler.step()
    if best_state is None:
        raise RuntimeError('No valid source checkpoint')
    restore_adapted_state(model, best_state)
    return {
        'source_validation': best,
        'selected_epoch': best_epoch,
        'epochs_completed': len(history),
        'global_step': global_step,
        'history': history,
    }

def _targets(backbone):
    return resolve_attention_target_modules(backbone, last_n_blocks=2, target_types=['attention_qkv', 'attention_output'])

def basis_identity(config, split):
    c = config['training']
    return digest({
        'split': split['source_fingerprint'],
        'seed': int(c['seed']),
        'backbone': config['backbone'],
        'transform': {k: config['dataset'][k] for k in ('resize_size', 'crop_size')},
        'batch_size_per_domain': int(c['batch_size_per_domain']),
        'num_workers': int(c['num_workers']),
        'probe_sampler': c['sampler'],
        'probe_classifier_lr': 0.01,
        'probe_patience': 10,
        'rank': 8,
        'probe_epochs': 3,
        'batches': 50,
    })

def prepare_gradient_bases(config, train, val, split):
    c = config['training']
    seed = int(c['seed'])
    key = basis_identity(config, split)
    cache = Path(config['basis']['cache_dir']) / key / 'bases.pt'
    if cache.exists():
        payload = torch.load(cache, map_location='cpu', weights_only=True)
        if payload.get('identity') != key:
            raise ValueError('Basis cache identity mismatch')
        return payload['bases']
    set_seed(seed)
    backbone = build_backbone(config)
    probe = GradientProbe(backbone, num_classes=NUM_CLASSES[config['dataset']['name']])
    fit_source(probe, config, train, val, epochs=3, probe=True, split=split)
    device = torch.device(c['device'])
    probe.to(device)
    loaders = epoch_loaders(config, train, val, 0, stream=20000, policy=c['sampler'], source_fingerprint=split['source_fingerprint'])
    set_seed(20000 + seed)
    statistics = collect_gradient_sufficient_statistics(model=probe, layers=_targets(backbone), loader=loaders['train'], device=device, domain_names={i: d for i, d in enumerate(split['domains']) if d != config['dataset']['target_domain']}, num_batches=50, accumulation_device=torch.device('cpu'), accumulation_dtype=torch.float64)
    bases = gradient_bases(statistics)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open('xb') as f:
        torch.save({'identity': key, 'bases': bases}, f)
    del statistics, probe, backbone, loaders
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return bases

def build_final_model(config, bases=None):
    seed = int(config['training']['seed'])
    set_seed(30000 + seed)
    backbone = build_backbone(config)
    if config['method']['name'] == 'random_fixed' and bases is None:
        bases = random_bases(_targets(backbone), seed=seed)
    model = AdapterClassifier(backbone, num_classes=NUM_CLASSES[config['dataset']['name']], method=config['method']['name'], rank=8, alpha=8, dropout=0.0, bases=bases)
    reset_classifier(model, seed)
    return (model, bases or {})

def scientific_identity(config):
    c = config['training']
    return {
        'backbone': 'dinov3_vits16' if config['backbone']['family'] == 'dinov3' else 'cradio_v3_b',
        'dataset': config['dataset']['name'],
        'target': config['dataset']['target_domain'],
        'method': config['method']['name'],
        'seed': int(c['seed']),
        'adapter_lr': float(c['adapter_lr']),
        'sampler': c['sampler'],
    }

def _configure_cuda_if_needed(device_spec: str) -> None:
    if str(device_spec).startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; choose CPU explicitly')
        torch.set_num_threads(8)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False

def run_train(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _configure_cuda_if_needed(config['training']['device'])
    train, val, split = build_source_split(config)
    write_json(output / 'config.json', config)
    write_json(output / 'split.json', split)
    protocol = copy.deepcopy(config)
    protocol['training'].pop('adapter_lr')
    protocol['training'].pop('seed')
    receipt = {
        'schema': 'source_fit.v1',
        'source_only': True,
        'identity': scientific_identity(config),
        'protocol_sha256': digest(protocol),
        'source_fingerprint': split['source_fingerprint'],
        'target_access': 0,
    }
    try:
        bases = None
        method = config['method']['name']
        if method in ('mean_gradient_fixed', 'second_moment_fixed'):
            bases = prepare_gradient_bases(config, train, val, split)[method]
        model, bases = build_final_model(config, bases)
        result = fit_source(model, config, train, val, checkpoint=output / 'checkpoint_best.pt', bases=bases, split=split)
    except NumericalDivergence as error:
        receipt.update(status='numerical_divergence', error=str(error))
        write_json(output / 'source.json', receipt)
        return receipt
    history = result.pop('history')
    write_json(output / 'source_history.json', history)
    receipt.update(status='complete', **result, checkpoint={'path': 'checkpoint_best.pt', 'sha256': sha256(output / 'checkpoint_best.pt')})
    write_json(output / 'source.json', receipt)
    return receipt

def run_evaluate(checkpoint, output, *, selection=None, path_config=None, device=None, data_path=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    checkpoint = Path(checkpoint)
    checkpoint_sha = sha256(checkpoint)
    payload = load_checkpoint(checkpoint)
    config = copy.deepcopy(payload['config'])
    selection_sha = None
    if selection:
        freeze = json.loads(Path(selection).read_text())
        if freeze.get('schema') != 'source_selection.v1' or freeze.get('source_only') is not True or freeze.get('target_access_before_freeze') != 0:
            raise ValueError('Evaluation requires a source-only LR freeze')
        selection_sha = sha256(selection)
        if checkpoint_sha not in {r['checkpoint_sha256'] for r in freeze['selected_cells']}:
            raise ValueError('Checkpoint is not in the source-frozen selected set')
    if path_config:
        if path_config['backbone']['family'] != config['backbone']['family']:
            raise ValueError('Backbone family mismatch')
        for key in ('repo_dir', 'weights', 'snapshot_path'):
            if key in path_config['backbone']:
                config['backbone'][key] = path_config['backbone'][key]
        config['dataset']['path'] = path_config['dataset']['path']
    if data_path:
        config['dataset']['path'] = data_path
    if device:
        config['training']['device'] = device
    _configure_cuda_if_needed(config['training']['device'])
    model, _ = build_final_model(config, payload['bases'])
    restore_adapted_state(model, payload['state'])
    resolved_device = torch.device(config['training']['device'])
    model.to(resolved_device)
    dataset, membership = build_target_dataset(config, payload['split'])
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=int(config['training']['num_workers']), worker_init_fn=worker_seed, generator=torch.Generator().manual_seed(70000 + int(config['training']['seed'])))
    score = evaluate_source(model, loader, device=resolved_device)
    if score['num_samples'] != len(dataset):
        raise RuntimeError('Target sample count mismatch')
    receipt = {
        'schema': 'target_evaluation.v1',
        'identity': scientific_identity(config),
        'accuracy': score['accuracy'],
        'num_samples': score['num_samples'],
        'checkpoint_sha256': checkpoint_sha,
        'source_validation': payload['source_validation'],
        'selected_epoch': payload['epoch'],
        'target_membership_sha256': membership,
        'source_selection_sha256': selection_sha,
        'lr_policy': 'source_selected' if selection else 'predeclared_single_fit',
    }
    write_json(output, receipt)
    return receipt
