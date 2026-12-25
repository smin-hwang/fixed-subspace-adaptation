from __future__ import annotations
import math
from collections.abc import Mapping
import torch
from torch import nn
from torch.nn import functional as F
from src.config import METHOD_IDS
from src.models import resolve_attention_target_modules

class _LinearAdapter(nn.Module):

    def __init__(self, base: nn.Linear, *, alpha: float, rank: int, dropout: float) -> None:
        super().__init__()
        if not 1 <= rank <= min(base.in_features, base.out_features):
            raise ValueError('rank must fit within the base linear dimensions')
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout))
        self.merged = False
        for parameter in self.base.parameters():
            parameter.requires_grad = False

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    @property
    def delta_weight(self) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def merge(self) -> None:
        if not self.merged:
            self.base.weight.add_(self.delta_weight.to(self.base.weight.dtype))
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight.sub_(self.delta_weight.to(self.base.weight.dtype))
            self.merged = False

class LoRALinear(_LinearAdapter):

    def __init__(self, base: nn.Linear, *, rank: int, alpha: float, dropout: float=0.0) -> None:
        super().__init__(base, alpha=alpha, rank=rank, dropout=dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def delta_weight(self) -> torch.Tensor:
        return self.lora_B @ self.lora_A * self.scaling

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.base(inputs)
        if self.merged:
            return output
        update = F.linear(F.linear(self.dropout(inputs), self.lora_A), self.lora_B)
        return output + update * self.scaling

class FixedOutputLoRALinear(_LinearAdapter):

    def __init__(self, base: nn.Linear, *, basis: torch.Tensor, alpha: float, dropout: float=0.0) -> None:
        if basis.ndim != 2 or basis.shape[0] != base.out_features:
            raise ValueError('basis must have shape [out_features, rank]')
        rank = int(basis.shape[1])
        super().__init__(base, alpha=alpha, rank=rank, dropout=dropout)
        basis = basis.detach().to(device=base.weight.device, dtype=base.weight.dtype)
        identity = torch.eye(rank, device=basis.device, dtype=basis.dtype)
        if not torch.allclose(basis.T @ basis, identity, atol=0.0001, rtol=0.0001):
            raise ValueError('basis columns must be orthonormal')
        self.register_buffer('output_basis', basis.clone())
        self.lora_A = nn.Parameter(torch.zeros(rank, base.in_features))

    @property
    def delta_weight(self) -> torch.Tensor:
        return self.output_basis @ self.lora_A * self.scaling

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.base(inputs)
        if self.merged:
            return output
        coordinates = F.linear(self.dropout(inputs), self.lora_A)
        return output + F.linear(coordinates, self.output_basis) * self.scaling

    def relative_subspace_residual(self) -> torch.Tensor:
        delta = self.delta_weight
        projection = self.output_basis @ (self.output_basis.T @ delta)
        return (delta - projection).norm() / delta.norm().clamp_min(1e-12)

class PiCaLinear(_LinearAdapter):
    """PiCa translated to PyTorch's transposed ``nn.Linear`` convention.

    If the paper writes ``Delta W = U B`` for ``X W``, PyTorch stores
    ``W.T``.  The effective PyTorch update is therefore ``B.T @ U.T``:
    a shared trainable output coefficient times a layer-specific fixed row
    basis.  ``shared_coefficient`` is intentionally the same Parameter object
    for like-function layers.
    """

    def __init__(self, base: nn.Linear, *, input_basis: torch.Tensor, shared_coefficient: nn.Parameter, alpha: float, dropout: float=0.0) -> None:
        if input_basis.ndim != 2 or input_basis.shape[1] != base.in_features:
            raise ValueError('PiCa input basis must have shape [rank, in_features]')
        rank = int(input_basis.shape[0])
        super().__init__(base, alpha=alpha, rank=rank, dropout=dropout)
        if tuple(shared_coefficient.shape) != (base.out_features, rank):
            raise ValueError('PiCa shared coefficient must have shape [out_features, rank]')
        input_basis = input_basis.detach().to(device=base.weight.device, dtype=base.weight.dtype)
        identity = torch.eye(rank, device=input_basis.device, dtype=input_basis.dtype)
        if not torch.allclose(input_basis @ input_basis.T, identity, atol=0.0001, rtol=0.0001):
            raise ValueError('PiCa input-basis rows must be orthonormal')
        self.register_buffer('input_basis', input_basis.clone())
        self.shared_coefficient = shared_coefficient

    @property
    def delta_weight(self) -> torch.Tensor:
        return self.shared_coefficient @ self.input_basis * self.scaling

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.base(inputs)
        if self.merged:
            return output
        coordinates = F.linear(self.dropout(inputs), self.input_basis)
        return output + F.linear(coordinates, self.shared_coefficient) * self.scaling

def _replace(root: nn.Module, name: str, module: nn.Module) -> None:
    parent_name, separator, child_name = name.rpartition('.')
    if not separator:
        raise ValueError(f'Expected qualified module name: {name}')
    setattr(root.get_submodule(parent_name), child_name, module)

def inject_standard_lora(root: nn.Module, targets: Mapping[str, nn.Linear], *, rank: int, alpha: float, dropout: float) -> dict[str, LoRALinear]:
    adapters = {}
    for name, layer in targets.items():
        adapter = LoRALinear(layer, rank=rank, alpha=alpha, dropout=dropout)
        _replace(root, name, adapter)
        adapters[name] = adapter
    return adapters

def inject_fixed_output_lora(root: nn.Module, targets: Mapping[str, nn.Linear], bases: Mapping[str, torch.Tensor], *, alpha: float, dropout: float) -> dict[str, FixedOutputLoRALinear]:
    missing = set(targets) - set(bases)
    if missing:
        raise KeyError(f'Missing bases: {sorted(missing)}')
    adapters = {}
    for name, layer in targets.items():
        adapter = FixedOutputLoRALinear(layer, basis=bases[name], alpha=alpha, dropout=dropout)
        _replace(root, name, adapter)
        adapters[name] = adapter
    return adapters

def _pica_group(name: str) -> str:
    if name.endswith('attn.qkv'):
        return 'attn.qkv'
    if name.endswith('attn.proj'):
        return 'attn.proj'
    raise ValueError(f'No PiCa functional group for target: {name}')

def inject_pica(root: nn.Module, targets: Mapping[str, nn.Linear], *, rank: int, alpha: float, dropout: float) -> dict[str, PiCaLinear]:
    group_shapes: dict[str, tuple[int, int]] = {}
    for name, layer in targets.items():
        group = _pica_group(name)
        shape = (layer.out_features, rank)
        if group in group_shapes and group_shapes[group] != shape:
            raise ValueError(f'PiCa group {group} contains incompatible layer shapes')
        group_shapes[group] = shape
    first_weight = next(iter(targets.values())).weight
    shared = {group: nn.Parameter(torch.zeros(shape, device=first_weight.device, dtype=first_weight.dtype)) for group, shape in group_shapes.items()}
    adapters = {}
    for name, layer in targets.items():
        with torch.no_grad():
            _u, _s, vh = torch.linalg.svd(layer.weight.detach().to(torch.float64), full_matrices=False)
            input_basis = vh[:rank].to(dtype=layer.weight.dtype)
        adapter = PiCaLinear(layer, input_basis=input_basis, shared_coefficient=shared[_pica_group(name)], alpha=alpha, dropout=dropout)
        _replace(root, name, adapter)
        adapters[name] = adapter
    return adapters
class AdapterClassifier(nn.Module):

    def __init__(self, backbone, *, num_classes, method, rank=8, alpha=8, dropout=0.0, bases=None):
        super().__init__()
        self.backbone = backbone
        self.backbone.freeze()
        targets = resolve_attention_target_modules(backbone, last_n_blocks=2, target_types=['attention_qkv', 'attention_output'])
        if method == 'standard_lora':
            self.adapters = inject_standard_lora(backbone, targets, rank=rank, alpha=alpha, dropout=dropout)
        elif method == 'pica':
            self.adapters = inject_pica(backbone, targets, rank=rank, alpha=alpha, dropout=dropout)
        elif method in ('random_fixed', 'mean_gradient_fixed', 'second_moment_fixed'):
            if bases is None:
                raise ValueError('Fixed-output adaptation requires output bases')
            self.adapters = inject_fixed_output_lora(backbone, targets, bases, alpha=alpha, dropout=dropout)
        else:
            raise ValueError(f'Unknown method: {method}')
        self.classifier = nn.Linear(backbone.feature_dim, num_classes)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.model.eval()
        for adapter in self.adapters.values():
            adapter.train(mode)
        self.classifier.train(mode)
        return self

    def forward(self, images):
        return self.classifier(self.backbone(images))

class GradientProbe(nn.Module):

    def __init__(self, backbone, *, num_classes):
        super().__init__()
        self.backbone = backbone
        backbone.freeze()
        self.classifier = nn.Linear(backbone.feature_dim, num_classes)

    def forward(self, images):
        return self.classifier(self.backbone(images))

def reset_classifier(model, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(40000 + seed)
        model.classifier = nn.Linear(model.classifier.in_features, model.classifier.out_features)
