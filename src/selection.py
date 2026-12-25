"""Source-only LR decisions and equal-target, equal-seed aggregation."""
from __future__ import annotations
from collections import defaultdict
import json, math, os, statistics
from pathlib import Path
from src.config import DOMAINS
from src.utils import sha256, write_json
TIE_PRIORITY = (0.01, 0.003, 0.03, 0.001, 0.1, 0.0003, 0.3)
GROUP_KEYS = ('backbone', 'dataset', 'target', 'method', 'sampler')

def select_source_lrs(records):
    groups = defaultdict(list)
    for row in records:
        groups[tuple((row['identity'][k] for k in GROUP_KEYS))].append(row)
    if not groups:
        raise ValueError('No source results')
    choices = []
    selected = []
    for group, rows in sorted(groups.items()):
        if len({r.get('protocol_sha256', '') for r in rows}) != 1:
            raise ValueError('Different training protocols in one LR comparison')
        arms = defaultdict(list)
        for row in rows:
            if row.get('source_only') is not True or row.get('target_access') != 0:
                raise ValueError('Source selector requires target-blind receipts')
            if row['status'] not in ('complete', 'numerical_divergence'):
                raise ValueError('Nonterminal source fit')
            arms[float(row['identity']['adapter_lr'])].append(row)
        if set(arms) - set(TIE_PRIORITY):
            raise ValueError('LR outside the maintained exact-tie priority grid')
        means = {}
        eligibility = {}
        fingerprints = {}
        for lr, same in arms.items():
            same = sorted(same, key=lambda r: r['identity']['seed'])
            if [r['identity']['seed'] for r in same] != [0, 1, 2]:
                raise ValueError('Each tested LR must have exactly three terminal seeds: 0,1,2')
            for row in same:
                seed = row['identity']['seed']
                fp = row.get('source_fingerprint', '')
                if seed in fingerprints and fingerprints[seed] != fp:
                    raise ValueError('Source membership differs across LR arms')
                fingerprints[seed] = fp
            eligibility[lr] = all((r['status'] == 'complete' for r in same))
            if eligibility[lr]:
                scores = [float(r['source_validation']) for r in same]
                if not all((math.isfinite(v) and 0 <= v <= 1 for v in scores)):
                    raise ValueError('Invalid source score')
                means[lr] = sum(scores) / 3
        candidates = [lr for lr in TIE_PRIORITY if lr in means]
        if not candidates:
            raise ValueError('No fully eligible three-seed LR')
        winner = max(candidates, key=lambda lr: means[lr])
        choices.append({
            'group': dict(zip(GROUP_KEYS, group)),
            'selected_lr': winner,
            'source_means': {str(k): v for k, v in means.items()},
            'eligible': {str(k): v for k, v in eligibility.items()},
        })
        selected.extend((r for r in rows if float(r['identity']['adapter_lr']) == winner))
    return (choices, selected)

def freeze_source_selection(index_path, output):
    index_path = Path(index_path)
    index = json.loads(index_path.read_text())
    paths = index['source_records']
    if len(paths) != index['planned_fits']:
        raise ValueError('Source plan is incomplete')
    rows = []
    bindings = []
    for name in paths:
        path = (index_path.parent / name).resolve()
        row = json.loads(path.read_text())
        if row['status'] == 'complete':
            checkpoint = (path.parent / row['checkpoint']['path']).resolve()
            if sha256(checkpoint) != row['checkpoint']['sha256']:
                raise ValueError('Source checkpoint hash mismatch')
            from src.utils import load_checkpoint
            from src.training import scientific_identity
            saved = load_checkpoint(checkpoint)
            if scientific_identity(saved['config']) != row['identity'] or saved['source_validation'] != row['source_validation'] or saved['epoch'] != row['selected_epoch']:
                raise ValueError('Source receipt/checkpoint scientific identity mismatch')
            row['checkpoint_path'] = str(checkpoint)
        rows.append(row)
        bindings.append({'path': os.path.relpath(path, Path(output).parent), 'sha256': sha256(path)})
    choices, selected = select_source_lrs(rows)
    payload = {
        'schema': 'source_selection.v1',
        'source_only': True,
        'target_access_before_freeze': 0,
        'planned_fits': len(rows),
        'valid_fits': sum((r['status'] == 'complete' for r in rows)),
        'numerical_divergence': sum((r['status'] == 'numerical_divergence' for r in rows)),
        'tie_priority': list(TIE_PRIORITY),
        'seed_arithmetic': 'seed0 -> seed1 -> seed2; sum/3; all three must be valid',
        'source_receipts': bindings,
        'choices': choices,
        'selected_cells': [{
            'identity': r['identity'],
            'checkpoint_sha256': r['checkpoint']['sha256'],
            'checkpoint_path': os.path.relpath(r['checkpoint_path'], Path(output).parent),
        } for r in selected],
    }
    write_json(output, payload)
    return payload

def aggregate_targets(records):
    groups = defaultdict(list)
    for r in records:
        i = r['identity']
        groups[i['backbone'], i['dataset'], i['method'], i['sampler'], r['lr_policy']].append(r)
    results = []
    for key, rows in sorted(groups.items()):
        backbone, dataset, method, sampler, policy = key
        expected = {(d, s) for d in DOMAINS[dataset] for s in (0, 1, 2)}
        pairs = [(r['identity']['target'], r['identity']['seed']) for r in rows]
        if len(pairs) != 12 or set(pairs) != expected:
            raise ValueError('Aggregation requires the complete four-target, three-seed panel without duplicates')
        lookup = {p: float(r['accuracy']) for p, r in zip(pairs, rows, strict=True)}
        if not all((math.isfinite(v) and 0 <= v <= 1 for v in lookup.values())):
            raise ValueError('Invalid target score')
        targets = {d: sum((lookup[d, s] for s in (0, 1, 2))) / 3 for d in DOMAINS[dataset]}
        seeds = [sum((lookup[d, s] for d in DOMAINS[dataset])) / 4 for s in (0, 1, 2)]
        macro = sum(targets.values()) / 4
        results.append({
            'backbone': backbone,
            'dataset': dataset,
            'method': method,
            'sampler': sampler,
            'lr_policy': policy,
            'macro_accuracy': macro,
            'target_means': targets,
            'seed_panel_means': seeds,
            'seed_panel_sd': statistics.stdev(seeds),
            'seed_panel_range': [min(seeds), max(seeds)],
        })
    return {
        'schema': 'target_summary.v1',
        'aggregation': 'equal-weight targets and seeds; descriptive seed sensitivity, not a population confidence interval',
        'results': results,
    }
