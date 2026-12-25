import json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch
from src.config import load_config, override_config
from src.data import build_source_split, epoch_loaders, build_target_dataset
ROOT = Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('command', [[], ['train'], ['evaluate'], ['evaluate-selected'], ['select'], ['aggregate']])
def test_cli_help_without_assets(command):
    result = subprocess.run([sys.executable, '-B', str(ROOT / 'main.py'), *command, '--help'], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout

def test_source_split_excludes_target_until_separate_evaluation(tmp_path):
    from src.config import DOMAINS
    for d in DOMAINS['pacs']:
        for label in range(7):
            folder = tmp_path / d / str(label)
            folder.mkdir(parents=True)
            for i in range(3):
                Image.fromarray(np.full((8, 8, 3), label * 20 + i, dtype=np.uint8)).save(folder / f'{i}.png')
    c = load_config(ROOT / 'configs/default.yaml')
    c['dataset']['path'] = str(tmp_path)
    c['training'].update(num_workers=0, batch_size_per_domain=2, sampler='domain_balanced_full_coverage')
    train, val, split = build_source_split(c)
    assert all((r['domain'] != 'art_painting' for r in split['source_train'] + split['source_validation']))
    assert not {r['row_index'] for r in train.rows} & {r['row_index'] for r in val.rows}
    loaders = epoch_loaders(c, train, val, 1)
    assert set(loaders) == {'train', 'source_val'}
    indices = [i for batch in loaders['train'] for i in batch['index'].tolist()]
    assert set(indices) == {r['row_index'] for r in train.rows}
    target, _ = build_target_dataset(c, split)
    assert len(target) == 21 and all((r['domain'] == 'art_painting' for r in target.rows))

def test_grid_plan_does_not_train_or_create_output(tmp_path):
    result = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/run_source_grid.py'), '--output', str(tmp_path / 'not-created'), '--methods', 'random_fixed'], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '36 source fits' in result.stdout and 'no training started' in result.stdout
    assert not (tmp_path / 'not-created').exists()

def test_huggingface_source_filter_never_uses_target_labels(tmp_path):
    from datasets import Dataset, DatasetDict, Features, Image as HFImage, Value
    from src.config import DOMAINS
    images, domains, labels = ([], [], [])
    for domain in DOMAINS['pacs']:
        for label in range(7):
            for i in range(3):
                images.append(Image.fromarray(np.full((8, 8, 3), label * 10 + i, dtype=np.uint8)))
                domains.append(domain)
                labels.append(-99 if domain == 'art_painting' else label)
    dataset = Dataset.from_dict({'image': images, 'domain': domains, 'label': labels}, features=Features({'image': HFImage(), 'domain': Value('string'), 'label': Value('int64')}))
    saved = tmp_path / 'arrow'
    DatasetDict({'train': dataset}).save_to_disk(saved)
    c = load_config(ROOT / 'configs/default.yaml')
    c['dataset'].update(path=str(saved), format='huggingface')
    train, val, split = build_source_split(c)
    assert len(train) == 42 and len(val) == 21
    assert all((r['domain'] != 'art_painting' and 0 <= r['label'] < 7 for r in split['source_train'] + split['source_validation']))
    assert train[0]['image'].shape == (3, 224, 224)
