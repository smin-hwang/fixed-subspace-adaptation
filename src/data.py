from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import hashlib, json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from src.transforms import build_backbone_transform
from src.samplers import build_sampler
from src.utils import digest, worker_seed

def stratified_train_val_indices(labels: list[int], *, validation_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError('validation_ratio must be in (0, 1)')
    rng = np.random.default_rng(seed)
    by_label: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        by_label[int(label)].append(idx)
    train_indices: list[int] = []
    val_indices: list[int] = []
    for label_indices in by_label.values():
        shuffled = np.array(label_indices, dtype=np.int64)
        rng.shuffle(shuffled)
        val_count = max(1, int(round(len(shuffled) * validation_ratio)))
        val_indices.extend(shuffled[:val_count].tolist())
        train_indices.extend(shuffled[val_count:].tolist())
    train_indices.sort()
    val_indices.sort()
    return (train_indices, val_indices)
from src.config import DOMAINS, NUM_CLASSES
from src.utils import sha256
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}

def _folder_rows(root, domains, classes=None):
    root = Path(root)
    if classes is None:
        classes = sorted((p.name for p in (root / domains[0]).iterdir() if p.is_dir()))
    rows = []
    for domain in domains:
        folder = root / domain
        if not folder.is_dir():
            raise FileNotFoundError(f'Missing domain directory: {domain}')
        if sorted((p.name for p in folder.iterdir() if p.is_dir())) != classes:
            raise ValueError(f'Inconsistent class directories in {domain}')
        for label, name in enumerate(classes):
            for path in sorted((folder / name).rglob('*')):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    rows.append({
                        'row_index': len(rows),
                        'domain': domain,
                        'label': label,
                        'relative_path': path.relative_to(root).as_posix(),
                        'sha256': sha256(path),
                    })
    if not rows:
        raise ValueError('No supported images found')
    return (rows, classes)

def _hf_source_rows(config):
    from datasets import DatasetDict, load_from_disk
    c = config['dataset']
    stored = load_from_disk(c['path'])
    if not isinstance(stored, DatasetDict) or 'train' not in stored:
        raise ValueError('Expected a saved DatasetDict with a train split')
    ds = stored['train']
    if not {'image', 'domain', 'label'} <= set(ds.column_names):
        raise ValueError('Dataset requires image/domain/label columns')
    domains = [str(d) for d in ds['domain']]
    if set(domains) != set(DOMAINS[c['name']]):
        raise ValueError('Dataset domain identities do not match the selected benchmark')
    source = [i for i, d in enumerate(domains) if d != c['target_domain']]
    labels = [int(v) for v in ds.select(source)['label']]
    classes = getattr(ds.features['label'], 'names', None)
    rows = [{'row_index': i, 'domain': domains[i], 'label': label} for i, label in zip(source, labels, strict=True)]
    return (ds, rows, classes, ds._fingerprint)

def split_source_rows(rows, *, domains, target, seed, validation_ratio=0.2):
    result = {'source_train': [], 'source_validation': []}
    for domain in domains:
        if domain == target:
            continue
        part = [r for r in rows if r['domain'] == domain]
        if not part:
            raise ValueError(f'Missing source domain: {domain}')
        train, val = stratified_train_val_indices([r['label'] for r in part], validation_ratio=validation_ratio, seed=seed + domains.index(domain))
        result['source_train'].extend((part[i] for i in train))
        result['source_validation'].extend((part[i] for i in val))
    return result

def validate_membership(parts, rows, *, target):
    by_index = {r['row_index']: r for r in rows}
    if len(by_index) != len(rows):
        raise ValueError('Duplicate source sample index')
    all_indices = []
    for role in ('source_train', 'source_validation'):
        if not parts.get(role):
            raise ValueError(f'Empty {role}')
        for r in parts[role]:
            if r['domain'] == target or r['row_index'] not in by_index:
                raise ValueError('Non-source sample in source membership')
            current = by_index[r['row_index']]
            if current['domain'] != r['domain'] or current['label'] != int(r['label']):
                raise ValueError('Source membership no longer matches the dataset')
            if 'sha256' in r and r['sha256'] != current.get('sha256'):
                raise ValueError('Source image content changed')
            all_indices.append(r['row_index'])
    if len(all_indices) != len(set(all_indices)) or set(all_indices) != set(by_index):
        raise ValueError('Source membership must partition the entire source universe without overlap')

def transform(config, train):
    c = config['dataset']
    return build_backbone_transform(family=config['backbone']['family'], train=train, resize_size=int(c['resize_size']), crop_size=c.get('crop_size'), augmentation='domainbed', random_resized_crop_scale=(0.7, 1.0), horizontal_flip_probability=0.5, color_jitter=0.3, grayscale_probability=0.1)

class SourceDataset(Dataset):

    def __init__(self, rows, *, root, domains, transform, hf_dataset=None):
        self.rows = rows
        self.root = Path(root)
        self.ids = {d: i for i, d in enumerate(domains)}
        self.transform = transform
        self.view = hf_dataset.select([r['row_index'] for r in rows]) if hf_dataset is not None else None

    def __len__(self):
        return len(self.rows)

    def domain_ids(self):
        return [self.ids[r['domain']] for r in self.rows]

    def __getitem__(self, i):
        r = self.rows[i]
        if self.view is None:
            path = self.root / r['relative_path']
            if sha256(path) != r['sha256']:
                raise ValueError('Image content changed after split construction')
            with Image.open(path) as handle:
                image = handle.convert('RGB')
        else:
            value = self.view[i]
            if str(value['domain']) != r['domain'] or int(value['label']) != r['label']:
                raise ValueError('Arrow row identity mismatch')
            image = value['image'].convert('RGB')
        return {
            'image': self.transform(image),
            'label': torch.tensor(r['label'], dtype=torch.long),
            'domain': torch.tensor(self.ids[r['domain']], dtype=torch.long),
            'index': r['row_index'],
        }

def build_source_split(config):
    c = config['dataset']
    domains = list(DOMAINS[c['name']])
    target = c['target_domain']
    sources = [d for d in domains if d != target]
    seed = int(config['training']['seed'])
    ds = None
    snapshot = None
    if c['format'] == 'imagefolder':
        rows, classes = _folder_rows(c['path'], sources)
    else:
        ds, rows, classes, snapshot = _hf_source_rows(config)
    if classes is not None and len(classes) != NUM_CLASSES[c['name']]:
        raise ValueError('Wrong benchmark class count')
    if any((not 0 <= r['label'] < NUM_CLASSES[c['name']] for r in rows)):
        raise ValueError('Label outside the benchmark class range')
    manifest = c.get('split_manifest')
    if manifest:
        payload = json.loads(Path(manifest).read_text())
        if payload.get('target_domain_identity_only', target) != target or int(payload.get('seed', seed)) != seed:
            raise ValueError('Split manifest target/seed mismatch')
        parts = {k: payload[k] for k in ('source_train', 'source_validation')}
        validate_membership(parts, rows, target=target)
        by_index = {r['row_index']: r for r in rows}
        parts = {k: [by_index[r['row_index']] for r in v] for k, v in parts.items()}
    else:
        parts = split_source_rows(rows, domains=domains, target=target, seed=seed, validation_ratio=0.2)
    validate_membership(parts, rows, target=target)
    metadata = {
        'dataset': c['name'],
        'target_domain_identity_only': target,
        'seed': seed,
        'domains': domains,
        'classes': classes,
        'dataset_fingerprint': snapshot,
        'source_train': parts['source_train'],
        'source_validation': parts['source_validation'],
    }
    metadata['source_fingerprint'] = digest(metadata)
    common = {'root': c['path'], 'domains': domains, 'hf_dataset': ds}
    train = SourceDataset(parts['source_train'], transform=transform(config, True), **common)
    val = SourceDataset(parts['source_validation'], transform=transform(config, False), **common)
    return (train, val, metadata)

def epoch_loaders(config, train, val, epoch, *, stream=50000, policy=None, source_fingerprint=''):
    c = config['training']
    seed = int(c['seed'])
    workers = int(c['num_workers'])
    sampler = build_sampler(train.domain_ids(), batch_size_per_domain=int(c['batch_size_per_domain']), seed=seed, epoch=epoch, policy=policy or c['sampler'], source_fingerprint=source_fingerprint)
    return {
        'train': DataLoader(train, batch_sampler=sampler, num_workers=workers, worker_init_fn=worker_seed, generator=torch.Generator().manual_seed(stream + seed + epoch * 100000), persistent_workers=False),
        'source_val': DataLoader(val, batch_size=32, shuffle=False, num_workers=workers, worker_init_fn=worker_seed, generator=torch.Generator().manual_seed(60000 + seed + epoch * 100000), persistent_workers=False),
    }

def build_target_dataset(config, split):
    c = config['dataset']
    target = c['target_domain']
    domains = list(DOMAINS[c['name']])
    ds = None
    if c['format'] == 'imagefolder':
        rows, _ = _folder_rows(c['path'], [target], classes=split['classes'])
    else:
        from datasets import load_from_disk
        ds = load_from_disk(c['path'])['train']
        if ds._fingerprint != split['dataset_fingerprint']:
            raise ValueError('Dataset fingerprint differs from the source-stage checkpoint')
        indices = [i for i, d in enumerate(ds['domain']) if str(d) == target]
        labels = ds.select(indices)['label']
        rows = [{'row_index': i, 'domain': target, 'label': int(label)} for i, label in zip(indices, labels, strict=True)]
    if not rows or any((r['domain'] != target for r in rows)):
        raise ValueError('Target membership is empty or invalid')
    return (SourceDataset(rows, root=c['path'], domains=domains, transform=transform(config, False), hf_dataset=ds), digest(rows))
