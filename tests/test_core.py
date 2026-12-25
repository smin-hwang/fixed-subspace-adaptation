from collections import Counter
import copy, itertools, json, math, random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from src.config import load_config, METHOD_IDS
from src.gradients import random_bases, gradient_bases, collect_gradient_sufficient_statistics
from src.methods import LoRALinear, FixedOutputLoRALinear, PiCaLinear, AdapterClassifier, GradientProbe, reset_classifier
from src.models import resolve_attention_target_modules
from src.samplers import build_sampler, DomainBalancedScheduleBatchSampler
from src.selection import select_source_lrs, aggregate_targets
from src.training import configure_optimizer, fit_source
from src.utils import save_checkpoint, load_checkpoint, restore_adapted_state, adapted_state

class Block(nn.Module):

    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(12, 36)
        self.attn.proj = nn.Linear(12, 12)

    def forward(self, x):
        q, k, v = self.attn.qkv(x).chunk(3, dim=-1)
        return x + self.attn.proj(torch.tanh(q + k + v)) * 0.1

class ToyBackbone(nn.Module):
    family = 'dinov3'
    feature_dim = 12

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.blocks = nn.ModuleList([Block() for _ in range(3)])

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False
        self.model.eval()

    def forward(self, x):
        for block in self.model.blocks:
            x = block(x)
        return x

@pytest.mark.parametrize('name', ['default.yaml', 'cradio.yaml'])
def test_config(name):
    c = load_config(Path(__file__).resolve().parents[1] / 'configs' / name)
    assert c['method']['rank'] == c['method']['alpha'] == 8
    assert c['training']['sampler'] == 'domain_balanced_full_coverage'
    assert len(METHOD_IDS) == 5

@pytest.mark.parametrize('kind', ['standard', 'fixed', 'pica'])
def test_matrix_orientation_scaling_and_zero_initial_update(kind):
    torch.manual_seed(4)
    base = nn.Linear(10, 14).double()
    x = torch.randn(3, 5, 10, dtype=torch.float64)
    if kind == 'standard':
        adapter = LoRALinear(base, rank=3, alpha=6)
    elif kind == 'fixed':
        adapter = FixedOutputLoRALinear(base, basis=torch.linalg.qr(torch.randn(14, 3, dtype=torch.float64))[0], alpha=6)
    else:
        adapter = PiCaLinear(base, input_basis=torch.linalg.qr(torch.randn(10, 3, dtype=torch.float64))[0].T, shared_coefficient=nn.Parameter(torch.zeros(14, 3, dtype=torch.float64)), alpha=6)
    adapter = adapter.double()
    assert torch.equal(adapter(x), base(x))
    with torch.no_grad():
        for p in adapter.parameters():
            if p.requires_grad:
                p.normal_()
    torch.testing.assert_close(adapter(x), nn.functional.linear(x, base.weight + adapter.delta_weight, base.bias), atol=1e-12, rtol=1e-12)
    expected = adapter(x)
    adapter.merge()
    torch.testing.assert_close(adapter(x), expected, atol=1e-12, rtol=1e-12)
    adapter.unmerge()
    torch.testing.assert_close(adapter(x), expected, atol=1e-12, rtol=1e-12)

@pytest.mark.parametrize('method', list(METHOD_IDS))
def test_all_methods_target_identity_sharing_and_parameter_budget(method):
    torch.manual_seed(7)
    backbone = ToyBackbone()
    targets = resolve_attention_target_modules(backbone, last_n_blocks=2, target_types=['attention_qkv', 'attention_output'])
    assert list(targets) == [f'model.blocks.{b}.attn.{t}' for b in (1, 2) for t in ('qkv', 'proj')]
    bases = random_bases(targets, seed=0)
    model = AdapterClassifier(backbone, num_classes=7, method=method, bases=bases)
    reset_classifier(model, 0)
    count = sum((p.numel() for p in model.backbone.parameters() if p.requires_grad))
    assert count == 1152 if method == 'standard_lora' else count == 384
    if method == 'pica':
        assert model.adapters['model.blocks.1.attn.qkv'].shared_coefficient is model.adapters['model.blocks.2.attn.qkv'].shared_coefficient
        assert model.adapters['model.blocks.1.attn.proj'].shared_coefficient is model.adapters['model.blocks.2.attn.proj'].shared_coefficient
    model.train()
    assert not model.backbone.model.training
    assert all((a.training for a in model.adapters.values()))

def test_random_qr_and_gradient_basis_are_orthonormal_and_replayable():
    torch.manual_seed(13)
    layers = {'one': nn.Linear(10, 12), 'two': nn.Linear(11, 13)}
    before = torch.get_rng_state()
    a = random_bases(layers, seed=2)
    b = random_bases(layers, seed=2)
    assert torch.equal(before, torch.get_rng_state())
    for key in a:
        assert torch.equal(a[key], b[key])
        torch.testing.assert_close(a[key].T @ a[key], torch.eye(8), atol=1e-06, rtol=1e-06)
    gradient = torch.randn(12, 10, dtype=torch.float64)
    g = torch.randn(12, 12, dtype=torch.float64)
    stats = {'layers': {'one': {'gradient_mean': gradient, 'uncentered_second_moment': g @ g.T}}}
    bases = gradient_bases(stats)
    for by_layer in bases.values():
        torch.testing.assert_close(by_layer['one'].T @ by_layer['one'], torch.eye(8), atol=1e-06, rtol=1e-06)
    with pytest.raises(RuntimeError, match='near-degenerate'):
        gradient_bases({
            'layers': {'zero': {'gradient_mean': torch.zeros(12, 10), 'uncentered_second_moment': torch.zeros(12, 12)}},
        })

@pytest.mark.parametrize('sizes,quota', [([3, 7, 13], 2), ([1, 3, 11], 4), ([5, 8, 20], 4)])
def test_full_coverage_sampler_and_committed_offset(sizes, quota):
    ids = [d for d, n in enumerate(sizes) for _ in range(n)]
    sampler = DomainBalancedScheduleBatchSampler(ids, batch_size_per_domain=quota, seed=2, source_fingerprint='synthetic')
    full = list(sampler)
    assert set((i for b in full for i in b)) == set(range(len(ids)))
    for batch in full:
        assert Counter((ids[i] for i in batch)) == {0: quota, 1: quota, 2: quota}
    restored = DomainBalancedScheduleBatchSampler(ids, batch_size_per_domain=quota, seed=2, source_fingerprint='synthetic')
    restored.load_state_dict(sampler.state_dict(next_batch=1))
    assert list(restored) == full[1:]
    sampler.set_epoch(1)
    assert list(sampler) != full

def test_fixed_subset_option_and_default_full_coverage_sampler():
    ids = [0] * 17 + [1] * 32 + [2] * 49
    default_sampler = build_sampler(ids, batch_size_per_domain=4, seed=1, epoch=0)
    assert isinstance(default_sampler, DomainBalancedScheduleBatchSampler)
    a = build_sampler(ids, batch_size_per_domain=4, seed=1, epoch=0, policy='fixed_subset')
    b = build_sampler(ids, batch_size_per_domain=4, seed=1, epoch=1, policy='fixed_subset')
    assert len(a) == 4 and list(a) == list(b)
    assert len(set((i for batch in a for i in batch))) == 48

def source_rows():
    rows = []
    for lr, seed in itertools.product((0.003, 0.01, 0.03), (0, 1, 2)):
        rows.append({
            'identity': {
                'backbone': 'dinov3_vits16',
                'dataset': 'pacs',
                'target': 'photo',
                'method': 'random_fixed',
                'sampler': 'domain_balanced_full_coverage',
                'seed': seed,
                'adapter_lr': lr,
            },
            'status': 'complete',
            'source_only': True,
            'target_access': 0,
            'source_validation': 0.9,
            'source_fingerprint': f'split{seed}',
            'protocol_sha256': 'fixed-protocol',
        })
    return rows

def test_source_lr_exact_ties_seed_order_failure_and_no_target_use():
    rows = source_rows()
    random.Random(8).shuffle(rows)
    for r in rows:
        r['target_accuracy'] = 1 if r['identity']['adapter_lr'] == 0.03 else 0
    choices, selected = select_source_lrs(rows)
    assert choices[0]['selected_lr'] == 0.01 and len(selected) == 3
    for r in rows:
        if r['identity']['adapter_lr'] == 0.01 and r['identity']['seed'] == 0:
            r['status'] = 'numerical_divergence'
    choices, _ = select_source_lrs(rows)
    assert choices[0]['selected_lr'] == 0.003 and (not choices[0]['eligible']['0.01'])
    with pytest.raises(ValueError, match='three terminal seeds'):
        select_source_lrs(rows[:-1])

@pytest.mark.parametrize('mutation', ['target_access', 'duplicate', 'protocol', 'fingerprint'])
def test_source_lr_rejects_invalid_comparisons(mutation):
    rows = source_rows()
    if mutation == 'target_access':
        rows[0]['target_access'] = 1
    elif mutation == 'duplicate':
        rows.append(copy.deepcopy(rows[0]))
    elif mutation == 'protocol':
        rows[0]['protocol_sha256'] = 'other'
    else:
        rows[0]['source_fingerprint'] = 'changed'
    with pytest.raises(ValueError):
        select_source_lrs(rows)

@pytest.mark.parametrize('method', ['standard_lora', 'random_fixed', 'pica'])
def test_compact_checkpoint_roundtrip_and_ordered_optimizer(tmp_path, method):
    torch.manual_seed(5)
    backbone = ToyBackbone()
    bases = random_bases(resolve_attention_target_modules(backbone, last_n_blocks=2, target_types=['attention_qkv', 'attention_output']), seed=0)
    model = AdapterClassifier(backbone, num_classes=7, method=method, bases=bases)
    reset_classifier(model, 0)
    c = {'training': {'adapter_lr': 0.003, 'classifier_lr': 0.01}}
    opt = configure_optimizer(model, c)
    expected = [p for p in model.parameters() if p.requires_grad]
    assert [id(p) for g in opt.param_groups for p in g['params']] == list(map(id, expected))
    equal = configure_optimizer(model, {'training': {'adapter_lr': 0.01, 'classifier_lr': 0.01}})
    assert len(equal.param_groups) == 1
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.1)
    path = tmp_path / 'compact.pt'
    save_checkpoint(path, model=model, config=c, epoch=2, global_step=9, score=0.8, bases=bases)
    payload = load_checkpoint(path)
    assert not any((k.endswith('base.weight') for k in payload['state']))
    torch.manual_seed(5)
    other = AdapterClassifier(ToyBackbone(), num_classes=7, method=method, bases=bases)
    restore_adapted_state(other, payload['state'])
    x = torch.randn(2, 12)
    torch.testing.assert_close(other(x), model(x), atol=0, rtol=0)

class TensorSource(torch.utils.data.Dataset):

    def __len__(self):
        return 9

    def domain_ids(self):
        return [i % 3 for i in range(9)]

    def __getitem__(self, i):
        return {'image': torch.ones(12) * i / 10, 'label': i % 3, 'domain': i % 3, 'index': i}

def test_cpu_only_source_smoke_strict_first_max_and_early_stopping(tmp_path):
    torch.manual_seed(0)
    model = GradientProbe(ToyBackbone(), num_classes=3)
    ds = TensorSource()
    c = {
        'training': {
            'seed': 0,
            'device': 'cpu',
            'epochs': 4,
            'patience': 1,
            'sampler': 'domain_balanced_full_coverage',
            'num_workers': 0,
            'batch_size_per_domain': 1,
            'adapter_lr': 0.0,
            'classifier_lr': 0.0,
        },
    }
    result = fit_source(model, c, ds, ds, checkpoint=tmp_path / 'best.pt')
    assert result['selected_epoch'] == 0 and result['epochs_completed'] == 2
    cp = load_checkpoint(tmp_path / 'best.pt')
    assert cp['epoch'] == 0 and cp['scheduler']['T_max'] == 4

def test_aggregation_is_equal_domain_and_seed_weighted():
    from src.config import DOMAINS
    rows = []
    for target, seed in itertools.product(DOMAINS['pacs'], (0, 1, 2)):
        rows.append({
            'identity': {
                'backbone': 'dinov3_vits16',
                'dataset': 'pacs',
                'method': 'random_fixed',
                'sampler': 'domain_balanced_full_coverage',
                'target': target,
                'seed': seed,
            },
            'accuracy': 0.6 + 0.01 * seed,
            'lr_policy': 'source_selected',
            'num_samples': 1 if target == 'photo' else 1000,
        })
    result = aggregate_targets(rows)['results'][0]
    assert result['macro_accuracy'] == pytest.approx(0.61)
    with pytest.raises(ValueError, match='complete'):
        aggregate_targets(rows[:-1])

def test_source_freeze_binds_checkpoint_identity_before_toy_evaluation(tmp_path, monkeypatch):
    from src.config import load_config
    from src.selection import freeze_source_selection
    from src.training import scientific_identity, run_evaluate
    from src.utils import sha256, write_json
    import src.training as training
    cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/default.yaml')
    cfg['method']['name'] = 'standard_lora'
    cfg['training'].update(device='cpu', num_workers=0)
    torch.manual_seed(8)
    model = AdapterClassifier(ToyBackbone(), num_classes=7, method='standard_lora')
    reset_classifier(model, 0)
    files = []
    for lr, seed in itertools.product((0.003, 0.01, 0.03), (0, 1, 2)):
        c = copy.deepcopy(cfg)
        c['training'].update(adapter_lr=lr, seed=seed)
        folder = tmp_path / f'lr{lr}_s{seed}'
        checkpoint = folder / 'best.pt'
        save_checkpoint(checkpoint, model=model, config=c, epoch=0, global_step=1, score=0.9)
        record = {
            'identity': scientific_identity(c),
            'source_only': True,
            'target_access': 0,
            'status': 'complete',
            'protocol_sha256': 'synthetic-protocol',
            'source_fingerprint': f'split-{seed}',
            'source_validation': 0.9,
            'selected_epoch': 0,
            'checkpoint': {'path': 'best.pt', 'sha256': sha256(checkpoint)},
        }
        write_json(folder / 'source.json', record)
        files.append(str((folder / 'source.json').relative_to(tmp_path)))
    write_json(tmp_path / 'index.json', {'planned_fits': 9, 'source_records': files})
    freeze = freeze_source_selection(tmp_path / 'index.json', tmp_path / 'freeze.json')
    assert freeze['choices'][0]['selected_lr'] == 0.01 and len(freeze['selected_cells']) == 3
    reads = []
    monkeypatch.setattr(training, 'build_final_model', lambda *args: (copy.deepcopy(model), {}))

    def target(*args):
        reads.append(True)
        return (TensorSource(), 'synthetic-target')
    monkeypatch.setattr(training, 'build_target_dataset', target)
    with pytest.raises(ValueError, match='not in the source-frozen'):
        run_evaluate(tmp_path / 'lr0.003_s0/best.pt', tmp_path / 'rejected.json', selection=tmp_path / 'freeze.json')
    assert not reads
    result = run_evaluate(tmp_path / 'lr0.01_s0/best.pt', tmp_path / 'target.json', selection=tmp_path / 'freeze.json')
    assert len(reads) == 1 and result['num_samples'] == 9
    assert result['source_selection_sha256'] == sha256(tmp_path / 'freeze.json')
    first = tmp_path / files[0]
    altered = json.loads(first.read_text())
    altered['identity']['adapter_lr'] = 0.01
    first.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match='scientific identity mismatch'):
        freeze_source_selection(tmp_path / 'index.json', tmp_path / 'bad-freeze.json')


@pytest.mark.parametrize('field,value', [('model', 'unsupported'), ('weights_sha256', 'incorrect')])
def test_config_rejects_undocumented_backbone_checkpoints(field, value):
    from src.config import validate_config
    c = load_config(Path(__file__).resolve().parents[1] / 'configs/default.yaml')
    c['backbone'][field] = value
    with pytest.raises(ValueError):
        validate_config(c)



def test_basis_cache_identity_shares_lr_methods_but_binds_loader_settings():
    from src.training import basis_identity
    c = load_config(Path(__file__).resolve().parents[1] / 'configs/default.yaml')
    split = {'source_fingerprint': 'synthetic'}
    reference = basis_identity(c, split)
    other = copy.deepcopy(c)
    other['training']['adapter_lr'] = .3
    other['method']['name'] = 'second_moment_fixed'
    assert basis_identity(other, split) == reference
    for field, value in [('sampler', 'fixed_subset'), ('num_workers', 0), ('batch_size_per_domain', 8)]:
        changed = copy.deepcopy(c)
        changed['training'][field] = value
        assert basis_identity(changed, split) != reference


def test_probe_runs_three_epochs_independently_of_adapter_patience():
    class ConstantInput(TensorSource):
        def __getitem__(self, i):
            batch = super().__getitem__(i)
            batch['image'] = torch.zeros(12)
            return batch
    torch.manual_seed(9)
    model = GradientProbe(ToyBackbone(), num_classes=3)
    c = {'training': {'seed': 0, 'device': 'cpu', 'epochs': 50, 'patience': 1, 'sampler': 'domain_balanced_full_coverage',
                      'num_workers': 0, 'batch_size_per_domain': 1, 'adapter_lr': .01, 'classifier_lr': .01}}
    result = fit_source(model, c, ConstantInput(), ConstantInput(), epochs=3, probe=True)
    assert result['epochs_completed'] == 3 and result['selected_epoch'] == 0
