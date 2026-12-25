"""Small reproducibility and checkpoint helpers."""
from __future__ import annotations
import hashlib, json, os, random
from pathlib import Path
import numpy as np
import torch

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def worker_seed(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')

def adapted_state(model):
    names = {n for n, p in model.named_parameters(remove_duplicate=False) if p.requires_grad}
    names.update((n for n, _ in model.named_buffers(remove_duplicate=False) if n.endswith(('.output_basis', '.input_basis'))))
    return {n: t.detach().cpu().clone() for n, t in model.state_dict().items() if n in names}

def restore_adapted_state(model, state):
    expected = set(adapted_state(model))
    if set(state) != expected:
        raise ValueError('Adapter/classifier checkpoint keys do not match the model')
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise ValueError(result.unexpected_keys)
    if any((n in expected for n in result.missing_keys)):
        raise ValueError('Missing adapted parameter')

def save_checkpoint(path, *, model, config, epoch, global_step, score, optimizer=None, scheduler=None, bases=None, split=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'format': 'fixed_subspace_adaptation.v1',
        'state': adapted_state(model),
        'config': config,
        'epoch': epoch,
        'global_step': global_step,
        'source_validation': score,
        'bases': bases or {},
        'split': split or {},
    }
    if optimizer is not None:
        payload['optimizer'] = optimizer.state_dict()
    if scheduler is not None:
        payload['scheduler'] = scheduler.state_dict()
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('xb') as f:
        torch.save(payload, f)
    os.replace(temporary, path)

def load_checkpoint(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format') != 'fixed_subspace_adaptation.v1':
        raise ValueError('Unsupported checkpoint format')
    return payload
