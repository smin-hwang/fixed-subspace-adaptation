"""One flat YAML configuration and explicit command-line overrides."""
from __future__ import annotations
import copy
from pathlib import Path
import yaml
METHOD_IDS = (
    'standard_lora',
    'random_fixed',
    'mean_gradient_fixed',
    'second_moment_fixed',
    'pica',
)
DOMAINS = {
    'pacs': ('art_painting', 'cartoon', 'photo', 'sketch'),
    'officehome': ('Art', 'Clipart', 'Product', 'Real World'),
}
NUM_CLASSES = {'pacs': 7, 'officehome': 65}

def load_config(path):
    with Path(path).open() as f:
        config = yaml.safe_load(f)
    validate_config(config)
    return config

def validate_config(c):
    if c['method']['name'] not in METHOD_IDS:
        raise ValueError('Unsupported method')
    if c['dataset']['name'] not in DOMAINS:
        raise ValueError('Supported datasets are PACS and OfficeHome')
    if c['dataset']['target_domain'] not in DOMAINS[c['dataset']['name']]:
        raise ValueError('Unknown target domain')
    if c['dataset']['format'] not in ('imagefolder', 'huggingface'):
        raise ValueError('Unknown dataset format')
    if c['backbone']['family'] not in ('dinov3', 'cradio_v3'):
        raise ValueError('Unsupported backbone')
    b = c['backbone']
    expected_model = 'dinov3_vits16' if b['family'] == 'dinov3' else 'C-RADIOv3-B'
    if b.get('model') != expected_model:
        raise ValueError('Only the two documented backbone checkpoints are supported')
    if b['family'] == 'cradio_v3' and b.get('revision') != '44653a0482cf460bb4f12595fc3cc3dfecc403d1':
        raise ValueError('Unsupported C-RADIOv3-B revision')
    if b['family'] == 'dinov3' and b.get('weights_sha256') != '08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d':
        raise ValueError('Unsupported DINOv3 ViT-S/16 checkpoint hash')
    if c['method']['rank'] != 8 or c['method']['alpha'] != 8 or c['method']['dropout'] != 0:
        raise ValueError('The maintained paper configuration uses rank=alpha=8 and dropout=0')
    if c['training']['sampler'] not in ('fixed_subset', 'domain_balanced_full_coverage'):
        raise ValueError('Unknown sampler')
    if int(c['training']['epochs']) < 1 or int(c['training']['patience']) < 1:
        raise ValueError('epochs/patience must be positive')
    if int(c['training']['batch_size_per_domain']) < 1 or int(c['training']['seed']) < 0:
        raise ValueError('Invalid batch size or seed')
    if c['training']['adapter_lr'] <= 0 or c['training']['classifier_lr'] <= 0:
        raise ValueError('Learning rates must be positive')
    if c['basis']['probe_epochs'] != 3 or c['basis']['num_batches'] != 50:
        raise ValueError('Paper basis extraction uses a 3-epoch probe and 50 gradient minibatches')
    return c

def override_config(c, *, method=None, seed=None, adapter_lr=None, dataset=None, data_path=None, target=None, sampler=None, device=None):
    c = copy.deepcopy(c)
    for key, value in (('name', method),):
        if value is not None:
            c['method'][key] = value
    for key, value in (('seed', seed), ('adapter_lr', adapter_lr), ('sampler', sampler), ('device', device)):
        if value is not None:
            c['training'][key] = value
    for key, value in (('name', dataset), ('path', data_path), ('target_domain', target)):
        if value is not None:
            c['dataset'][key] = value
    return validate_config(c)
