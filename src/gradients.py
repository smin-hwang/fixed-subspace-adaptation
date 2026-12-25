from __future__ import annotations
from collections import Counter
from collections.abc import Mapping
from typing import Any
import torch
from torch import nn
ESTIMATOR_NAME = 'uncentered_minibatch_gradient_second_moment_with_mean_sum'

def _gradients(model: nn.Module, layers: Mapping[str, nn.Linear], images: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
    loss = nn.functional.cross_entropy(model(images), labels)
    gradients = torch.autograd.grad(loss, [layer.weight for layer in layers.values()])
    return {name: gradient.detach() for name, gradient in zip(layers, gradients, strict=True)}

def collect_gradient_sufficient_statistics(*, model: nn.Module, layers: Mapping[str, nn.Linear], loader, device: torch.device, domain_names: Mapping[int, str], num_batches: int, accumulation_device: torch.device=torch.device('cpu'), accumulation_dtype: torch.dtype=torch.float64) -> dict[str, Any]:
    """Collect mean-gradient and uncentered second-moment sufficient statistics.

    Statistics are accumulated in float64 on CPU over domain-balanced source
    minibatches using minibatch-mean cross-entropy gradients. Domain identities
    are verified on every batch; no target samples or per-domain backward passes
    are used.
    """
    if num_batches < 1 or not layers:
        raise ValueError('num_batches and target layers must be non-empty')
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    for layer in layers.values():
        layer.weight.requires_grad = True
    gradient_sums = {name: torch.zeros(tuple(layer.weight.shape), device=accumulation_device, dtype=accumulation_dtype) for name, layer in layers.items()}
    gradient_outer_sums = {name: torch.zeros(layer.out_features, layer.out_features, device=accumulation_device, dtype=accumulation_dtype) for name, layer in layers.items()}
    batch_manifest: list[dict[str, Any]] = []
    num_samples = 0
    num_collected_batches = 0
    allowed_domain_ids = set(domain_names)
    for batch_index, batch in enumerate(loader):
        if batch_index >= num_batches:
            break
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        domain_ids = batch['domain'].to(device)
        observed_ids = [int(value) for value in domain_ids.unique().tolist()]
        unknown = set(observed_ids) - allowed_domain_ids
        if unknown:
            raise RuntimeError(f'Non-source domain ids reached gradient statistics collection: {sorted(unknown)}')
        gradients = _gradients(model, layers, images, labels)
        for name, gradient in gradients.items():
            value = gradient.to(device=accumulation_device, dtype=accumulation_dtype)
            gradient_sums[name].add_(value)
            gradient_outer_sums[name].add_(value @ value.T)
        domain_counts = Counter((domain_names[int(identifier)] for identifier in domain_ids.tolist()))
        sample_indices = [int(value) for value in batch['index'].tolist()]
        batch_manifest.append({
            'batch_index': batch_index,
            'sample_indices': sample_indices,
            'domain_counts': dict(sorted(domain_counts.items())),
        })
        num_collected_batches += 1
        num_samples += int(labels.numel())
    if num_collected_batches != num_batches:
        raise RuntimeError(f'Gradient statistics requested {num_batches} batches but loader produced {num_collected_batches}')
    payload: dict[str, Any] = {}
    for layer_name, layer in layers.items():
        gradient_sum = gradient_sums[layer_name].cpu()
        gradient_outer_sum = gradient_outer_sums[layer_name].cpu()
        payload[layer_name] = {
            'weight_shape': list(layer.weight.shape),
            'gradient_sum': gradient_sum,
            'gradient_outer_sum': gradient_outer_sum,
            'gradient_mean': gradient_sum / num_collected_batches,
            'uncentered_second_moment': gradient_outer_sum / num_collected_batches,
        }
    return {
        'format_version': 1,
        'estimator': ESTIMATOR_NAME,
        'gradient_convention': 'domain_balanced_minibatch_mean_cross_entropy',
        'num_batches': num_collected_batches,
        'num_samples': num_samples,
        'source_domain_names': [domain_names[identifier] for identifier in sorted(domain_names)],
        'layers': payload,
        'batch_manifest': batch_manifest,
    }

def _cutoff_audit(values: torch.Tensor, rank: int) -> dict[str, Any]:
    values = values.to(torch.float64)
    if values.numel() <= rank:
        return {'cutoff_gap': None, 'near_degenerate_at_cutoff': False, 'relative_tolerance': 1e-10}
    gap = float(values[rank - 1] - values[rank])
    scale = max(abs(float(values[rank - 1])), abs(float(values[rank])), 1.0)
    return {
        'cutoff_gap': gap,
        'cutoff_gap_relative': gap / scale,
        'near_degenerate_at_cutoff': gap <= scale * 1e-10,
        'relative_tolerance': 1e-10,
    }

def random_bases(layers, *, seed, rank=8):
    generator = torch.Generator(device='cpu').manual_seed(seed)
    result = {}
    for name, layer in layers.items():
        matrix = torch.randn(layer.out_features, rank, generator=generator, dtype=torch.float64)
        result[name] = torch.linalg.qr(matrix, mode='reduced')[0].to(torch.float32)
    return result

def gradient_bases(statistics, *, rank=8):
    mean, second = ({}, {})
    for name, values in statistics['layers'].items():
        gradient = values['gradient_mean'].to(torch.float64)
        moment = values['uncentered_second_moment'].to(torch.float64)
        left, singular, _ = torch.linalg.svd(gradient, full_matrices=False)
        eigen, vectors = torch.linalg.eigh((moment + moment.T) * 0.5)
        order = torch.argsort(eigen, descending=True)
        if _cutoff_audit(singular, rank)['near_degenerate_at_cutoff']:
            raise RuntimeError(f'Mean rank cutoff is near-degenerate at {name}')
        if _cutoff_audit(eigen[order], rank)['near_degenerate_at_cutoff']:
            raise RuntimeError(f'Second-moment rank cutoff is near-degenerate at {name}')
        mean[name] = left[:, :rank].contiguous().to(torch.float32)
        second[name] = vectors[:, order[:rank]].contiguous().to(torch.float32)
    return {'mean_gradient_fixed': mean, 'second_moment_fixed': second}
