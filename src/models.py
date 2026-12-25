from __future__ import annotations
import sys, os, hashlib, importlib.util, json, subprocess
from pathlib import Path
from typing import Any
import torch
from torch import nn
DINOV3_MODEL_IDS = {'dinov3_vits16'}
C_RADIOV3_B_REPOSITORY_ID = 'nvidia/C-RADIOv3-B'
C_RADIOV3_B_REVISION = '44653a0482cf460bb4f12595fc3cc3dfecc403d1'
C_RADIOV3_B_CONFIG_SHA256 = 'f78c3717c6ba4059521ec4a5f70dfbc7c8b436f34202e893e9a7b55869ed9c5b'
C_RADIOV3_B_WEIGHTS_SHA256 = '27881c65f10ab2a16d4b2bda2d6f52ddc8410b0980837fc96914e72a7d190b9b'
DINOV3_ATTENTION_TARGETS = {'attention_qkv': 'attn.qkv', 'attention_output': 'attn.proj'}
DINOV3_TARGET_ALIASES = {'attn.qkv': 'attention_qkv', 'attn.proj': 'attention_output'}

class DINOv3Backbone(nn.Module):
    family = 'dinov3'

    def __init__(self, *, repo_dir: str | Path='third_party/dinov3', model_id: str='dinov3_vits16', pretrained: bool=True, weights: str | None=None, frozen: bool=True) -> None:
        super().__init__()
        if model_id not in DINOV3_MODEL_IDS:
            raise ValueError(f'Unsupported DINOv3 model_id: {model_id}')
        self.repo_dir = Path(repo_dir)
        self.model_id = model_id
        self.pretrained = bool(pretrained)
        self.weights = weights
        self.frozen = bool(frozen)
        self.model = self._load_model()
        self.feature_dim = self._infer_feature_dim()
        if self.frozen:
            self.freeze()

    def _load_model(self) -> nn.Module:
        if not self.repo_dir.exists():
            raise FileNotFoundError(f'DINOv3 repo not found: {self.repo_dir}')
        sys.path.insert(0, str(self.repo_dir.resolve()))
        if self.pretrained and (not self.weights):
            raise ValueError('DINOv3 pretrained=True requires an explicit checkpoint path or URL in backbone.weights. The local DINOv3 README documents loading with weights=<CHECKPOINT/URL/OR/PATH>.')
        from dinov3.hub import backbones
        builder = getattr(backbones, self.model_id)
        if not self.pretrained:
            return builder(pretrained=False)
        weight_path = Path(str(self.weights)).expanduser()
        if weight_path.is_file():
            model = builder(pretrained=False)
            checkpoint = torch.load(weight_path, map_location='cpu', weights_only=True)
            state_dict = self._unwrap_checkpoint(checkpoint)
            model.load_state_dict(state_dict, strict=True)
            return model
        return builder(pretrained=True, weights=self.weights)

    @staticmethod
    def _unwrap_checkpoint(checkpoint: Any) -> dict[str, torch.Tensor]:
        if not isinstance(checkpoint, dict):
            raise TypeError(f'Expected a DINOv3 checkpoint mapping, got {type(checkpoint).__name__}.')
        state_dict = checkpoint
        for key in ('state_dict', 'model'):
            candidate = checkpoint.get(key)
            if isinstance(candidate, dict):
                state_dict = candidate
                break
        if not state_dict or not all((isinstance(key, str) for key in state_dict)):
            raise TypeError('Checkpoint does not contain a valid state dict.')
        if all((key.startswith('module.') for key in state_dict)):
            state_dict = {key.removeprefix('module.'): value for key, value in state_dict.items()}
        return state_dict

    def _infer_feature_dim(self) -> int:
        if hasattr(self.model, 'embed_dim'):
            return int(self.model.embed_dim)
        if hasattr(self.model, 'num_features'):
            return int(self.model.num_features)
        with torch.inference_mode():
            output = self.forward(torch.zeros(1, 3, 256, 256))
        return int(output.shape[-1])

    def freeze(self) -> None:
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()

    def train(self, mode: bool=True):
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, 'forward_features'):
            output = self.model.forward_features(images)
            if isinstance(output, dict):
                if 'x_norm_clstoken' in output:
                    return output['x_norm_clstoken']
                if 'x_norm_patchtokens' in output:
                    return output['x_norm_patchtokens'].mean(dim=1)
            if isinstance(output, torch.Tensor):
                return output
        output = self.model(images)
        if isinstance(output, dict):
            if 'pooler_output' in output:
                return output['pooler_output']
            if 'last_hidden_state' in output:
                return output['last_hidden_state'][:, 0]
        if isinstance(output, (tuple, list)):
            output = output[0]
        if output.ndim == 3:
            output = output[:, 0]
        if output.ndim != 2:
            raise RuntimeError(f'Expected 2D backbone features, got shape {tuple(output.shape)}')
        return output

def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def validate_cradio_snapshot(snapshot_path: str | Path, *, repository_id: str=C_RADIOV3_B_REPOSITORY_ID, revision: str=C_RADIOV3_B_REVISION, provenance_path: str | Path | None=None) -> dict[str, Any]:
    """Validate that model weights and remote code share one pinned snapshot."""
    if repository_id != C_RADIOV3_B_REPOSITORY_ID:
        raise ValueError(f'Unsupported RADIO repository: {repository_id}')
    if revision != C_RADIOV3_B_REVISION:
        raise ValueError(f'Unapproved C-RADIOv3-B revision: {revision}')
    snapshot = Path(snapshot_path).expanduser().resolve()
    if not snapshot.is_dir():
        raise ValueError(f'snapshot_path must be a local C-RADIOv3-B snapshot directory; expected revision named {revision}')
    required = {'config.json', 'preprocessor_config.json', 'hf_model.py', 'model.safetensors'}
    missing = sorted((name for name in required if not (snapshot / name).is_file()))
    if missing:
        raise FileNotFoundError(f'Incomplete C-RADIOv3-B snapshot: {missing}')
    if _sha256_file(snapshot / 'config.json') != C_RADIOV3_B_CONFIG_SHA256:
        raise RuntimeError('Pinned C-RADIOv3-B config hash mismatch')
    if _sha256_file(snapshot / 'model.safetensors') != C_RADIOV3_B_WEIGHTS_SHA256:
        raise RuntimeError('Pinned C-RADIOv3-B weights hash mismatch')
    config = json.loads((snapshot / 'config.json').read_text(encoding='utf-8'))
    if config.get('version') != 'c-radio_v3-b':
        raise RuntimeError('Snapshot config is not C-RADIOv3-B')
    if config.get('auto_map', {}).get('AutoModel') != 'hf_model.RADIOModel':
        raise RuntimeError('Unexpected C-RADIOv3-B remote-code entry point')
    if provenance_path is not None:
        provenance = json.loads(Path(provenance_path).expanduser().resolve().read_text(encoding='utf-8'))
        if provenance.get('repository_id') != repository_id:
            raise RuntimeError('Checkpoint provenance repository mismatch')
        if provenance.get('resolved_revision_commit') != revision:
            raise RuntimeError('Checkpoint provenance revision mismatch')
        for row in provenance.get('files', []):
            local_file = snapshot / str(row['filename'])
            if not local_file.is_file() or _sha256_file(local_file) != row['sha256']:
                raise RuntimeError(f'Checkpoint provenance hash mismatch: {local_file}')
    return config

class CRADIOv3Backbone(nn.Module):
    """Pinned Hugging Face C-RADIOv3-B wrapper returning its summary embedding."""
    family = 'cradio_v3'

    def __init__(self, *, snapshot_path: str | Path, repository_id: str=C_RADIOV3_B_REPOSITORY_ID, revision: str=C_RADIOV3_B_REVISION, provenance_path: str | Path | None=None, frozen: bool=True) -> None:
        super().__init__()
        self.snapshot_path = Path(snapshot_path).expanduser().resolve()
        self.repository_id = str(repository_id)
        self.revision = str(revision)
        self.provenance_path = Path(provenance_path).expanduser().resolve() if provenance_path is not None else None
        self.frozen = bool(frozen)
        validate_cradio_snapshot(self.snapshot_path, repository_id=self.repository_id, revision=self.revision, provenance_path=self.provenance_path)
        self.model = self._load_model()
        summary_indices = getattr(self.model.radio_model, 'summary_idxs', None)
        if summary_indices is None:
            raise RuntimeError('C-RADIOv3-B did not expose pinned summary indices')
        self.feature_dim = int(self.model.model.embed_dim) * int(summary_indices.numel())
        if self.feature_dim != 2304:
            raise RuntimeError(f'Unexpected C-RADIOv3-B summary dimension: {self.feature_dim}')
        if self.frozen:
            self.freeze()

    def _load_model(self) -> nn.Module:
        if importlib.util.find_spec('einops') is None:
            raise ModuleNotFoundError('C-RADIOv3-B remote code requires einops; install the optional RADIO dependencies before constructing the model')
        module_cache = Path('.cache/hf_modules').resolve()
        os.environ.setdefault('HF_MODULES_CACHE', str(module_cache))
        from transformers import AutoConfig, AutoModel
        config = AutoConfig.from_pretrained(str(self.snapshot_path), trust_remote_code=True, local_files_only=True)
        return AutoModel.from_pretrained(str(self.snapshot_path), config=config, trust_remote_code=True, local_files_only=True, use_safetensors=True)

    def freeze(self) -> None:
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.model.eval()

    def train(self, mode: bool=True):
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = self.model(images)
        if isinstance(output, dict):
            output = output['backbone']
        summary = output.summary if hasattr(output, 'summary') else output[0]
        if summary.ndim != 2 or summary.shape[-1] != self.feature_dim:
            raise RuntimeError(f'Expected [batch,{self.feature_dim}] RADIO summary, got {tuple(summary.shape)}')
        return summary

def normalize_target_types(value: str | list[str] | tuple[str, ...]) -> list[str]:
    values = [value] if isinstance(value, str) else list(value)
    return [DINOV3_TARGET_ALIASES.get(item, item) for item in values]

def resolve_last_n_blocks(method_config: dict) -> int:
    target_blocks = method_config.get('target_blocks')
    last_n_blocks = method_config.get('last_n_blocks')
    if target_blocks is not None:
        if not isinstance(target_blocks, str) or not target_blocks.startswith('last_'):
            raise ValueError("method.target_blocks must use the form 'last_N'")
        try:
            parsed = int(target_blocks.removeprefix('last_'))
        except ValueError as error:
            raise ValueError("method.target_blocks must use the form 'last_N'") from error
        if last_n_blocks is not None and int(last_n_blocks) != parsed:
            raise ValueError('method.target_blocks and method.last_n_blocks disagree')
        return parsed
    return int(last_n_blocks if last_n_blocks is not None else 2)

def resolve_dinov3_target_modules(backbone: DINOv3Backbone, *, last_n_blocks: int, target_types: list[str]) -> dict[str, nn.Linear]:
    blocks = getattr(backbone.model, 'blocks', None)
    if blocks is None:
        raise TypeError('DINOv3 backbone does not expose transformer blocks')
    num_blocks = len(blocks)
    if not 1 <= last_n_blocks <= num_blocks:
        raise ValueError(f'last_n_blocks must be in [1, {num_blocks}]')
    unknown = set(target_types) - set(DINOV3_ATTENTION_TARGETS)
    if unknown:
        raise ValueError(f'Unsupported DINOv3 target types: {sorted(unknown)}')
    resolved: dict[str, nn.Linear] = {}
    for block_index in range(num_blocks - last_n_blocks, num_blocks):
        for target_type in target_types:
            suffix = DINOV3_ATTENTION_TARGETS[target_type]
            name = f'model.blocks.{block_index}.{suffix}'
            module = backbone.get_submodule(name)
            if not isinstance(module, nn.Linear):
                raise TypeError(f'Expected nn.Linear at {name}')
            resolved[name] = module
    return resolved

def resolve_cradio_target_modules(backbone: nn.Module, *, last_n_blocks: int, target_types: list[str]) -> dict[str, nn.Linear]:
    """Resolve semantic qkv/output targets in the pinned HF RADIO wrapper."""
    blocks = getattr(getattr(getattr(backbone.model, 'radio_model', None), 'model', None), 'blocks', None)
    if blocks is None:
        raise TypeError('C-RADIOv3 backbone does not expose transformer blocks')
    num_blocks = len(blocks)
    if not 1 <= last_n_blocks <= num_blocks:
        raise ValueError(f'last_n_blocks must be in [1, {num_blocks}]')
    unknown = set(target_types) - set(DINOV3_ATTENTION_TARGETS)
    if unknown:
        raise ValueError(f'Unsupported attention target types: {sorted(unknown)}')
    resolved: dict[str, nn.Linear] = {}
    for block_index in range(num_blocks - last_n_blocks, num_blocks):
        for target_type in target_types:
            suffix = DINOV3_ATTENTION_TARGETS[target_type]
            name = f'model.radio_model.model.blocks.{block_index}.{suffix}'
            module = backbone.get_submodule(name)
            if not isinstance(module, nn.Linear):
                raise TypeError(f'Expected nn.Linear at {name}')
            resolved[name] = module
    return resolved

def resolve_attention_target_modules(backbone: nn.Module, *, last_n_blocks: int, target_types: list[str]) -> dict[str, nn.Linear]:
    family = getattr(backbone, 'family', None)
    if family == 'dinov3':
        return resolve_dinov3_target_modules(backbone, last_n_blocks=last_n_blocks, target_types=target_types)
    if family == 'cradio_v3':
        return resolve_cradio_target_modules(backbone, last_n_blocks=last_n_blocks, target_types=target_types)
    raise TypeError(f'Unsupported backbone family for attention resolution: {family}')
RADIO_SOURCE_SHA256 = {
    'adaptor_base.py': '85b4c1d0a6d0c8c5ff9fdc8fb3afd7ee2be65407ee36600d6fedd5eabc4b7346',
    'adaptor_generic.py': '938444bbb6c8beafd6b5c5faa51567847f9be4a696929dbcd67f6cd6e4ea67e9',
    'adaptor_mlp.py': '0c720adfa8cddddae36b439c297756a4cd27066e2bdef8b648c862fca4bd8be4',
    'adaptor_registry.py': '16963e07de300e5f3cbd5e343aed111d04e4e55a50e07f50ccc2ab930883ea1e',
    'cls_token.py': '64ee35f128380c3bb9bc1a913e98ac328220be88964f2092686c637ef866fc79',
    'common.py': '93610c9498799cddfacedb78cb81c0a5bf57c2a29156368ad9391d628aa1cee3',
    'config.json': 'f78c3717c6ba4059521ec4a5f70dfbc7c8b436f34202e893e9a7b55869ed9c5b',
    'dinov2_arch.py': '5433d08522c28f46a69e710da1a86fc1d76fc03562dbb9b2b49baf5db21195d3',
    'dual_hybrid_vit.py': '86853ae2ed28c902529cd9b78201350e7dba1cf54ea9e57578241ecc0d88d867',
    'enable_cpe_support.py': 'f585ab4ee09da408f953f7080ed7380298aad63e51f7af00ad0de6e494a1c185',
    'enable_spectral_reparam.py': 'b8e703400604ee5f9cdfac0de9b857b7f5126aad8bba03604b04f52f7641d6cb',
    'eradio_model.py': '886bdce8f21a254c258c79aa50f16e6c2e67e7953576e84427a38a7175342b57',
    'extra_models.py': '71e28c3e350a53347c6d6abde204338c34762d37d238cce8615d2b9a474be216',
    'extra_timm_models.py': '6effb565218d0f81dd3ebe5c014037ed5a35e710fec583381e6812429c6749d6',
    'feature_normalizer.py': 'a74401f5220c2e5960d39addce9ba40f481efca9ab44bb9d96535ed23e1ef62b',
    'forward_intermediates.py': 'eb5a562d11edc655876eeb95bc1c3b4c7484b963dae41a3f76f7acd2a6906b9e',
    'hf_model.py': '69238cd1391ad3d3fae3c8363e54bfe55a94ce2d3cb6846be73960ec72d355a3',
    'input_conditioner.py': '72062d3b71877e1469e069cf090e5f35d6ad7abaeb451e56502f7f32dc6c1075',
    'open_clip_adaptor.py': 'd6b3569d03db1e1175df09745005f3d7443885f3208c50a563a3efbbaf28d0b0',
    'preprocessor_config.json': 'd397d592ffa2498e46885a6a891bcd25c17ff32437de948e6da347774e0a3883',
    'radio_model.py': 'ab5decb89b49b4a2c68b9a769738ad7e58a54e7515840977cbed6e5e6a457773',
    'vit_patch_generator.py': '591a6ae511fa38c56ee3bea70dce16ebd7854a52be8191a5749b9682c01bbb88',
    'vitdet.py': '5b83b4c7b90b797d854a6da2fd4093ce9210a52533d3f7ba6bf505793b6c68c3',
}

def build_backbone(config):
    c = config['backbone']
    if c['family'] == 'dinov3':
        expected_revision = c.get('repo_revision')
        if expected_revision:
            actual = subprocess.check_output(['git', '-C', str(c['repo_dir']), 'rev-parse', 'HEAD'], text=True).strip()
            if actual != expected_revision:
                raise ValueError('DINOv3 source revision mismatch')
        weights = Path(c['weights'])
        if not weights.is_file():
            raise FileNotFoundError('Download the official DINOv3 ViT-S/16 checkpoint and set backbone.weights')
        expected = c.get('weights_sha256')
        if expected and _sha256_file(weights) != expected:
            raise ValueError('DINOv3 checkpoint hash mismatch')
        return DINOv3Backbone(repo_dir=c['repo_dir'], model_id='dinov3_vits16', weights=str(weights), pretrained=True, frozen=True)
    if c['family'] == 'cradio_v3':
        snapshot = Path(c['snapshot_path'])
        for name, expected in RADIO_SOURCE_SHA256.items():
            if not (snapshot / name).is_file() or _sha256_file(snapshot / name) != expected:
                raise ValueError(f'Pinned C-RADIOv3-B code/config hash mismatch: {name}')
        return CRADIOv3Backbone(snapshot_path=snapshot, frozen=True)
    raise ValueError('Unsupported backbone')
