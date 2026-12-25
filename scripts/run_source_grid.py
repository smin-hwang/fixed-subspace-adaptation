"""Print a source-only learning-rate search grid; --execute opts into running it."""
from __future__ import annotations
import argparse, itertools, json, os, shlex, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import METHOD_IDS, DOMAINS, load_config
from src.utils import write_json

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/default.yaml')
    p.add_argument('--output', required=True)
    p.add_argument('--methods', nargs='+', choices=METHOD_IDS, default=list(METHOD_IDS))
    p.add_argument('--lrs', nargs='+', type=float, default=[0.003, 0.01, 0.03])
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(argv)
    config = load_config(args.config)
    root = Path(args.output)
    if len(set(args.lrs)) != len(args.lrs) or len(set(args.methods)) != len(args.methods):
        p.error('Duplicate LR or method in the source grid')
    if set(args.lrs) - {0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3}:
        p.error('Use the maintained three/five/conditional-seven LR grid')
    if args.execute and root.exists():
        raise FileExistsError('Use a fresh output directory for a source grid')
    planned = []
    for method, target, seed, lr in itertools.product(args.methods, DOMAINS[config['dataset']['name']], (0, 1, 2), args.lrs):
        out = root / f"{target.replace(' ', '_')}__{method}__seed{seed}__lr{lr:g}"
        cmd = [sys.executable, str(ROOT / 'main.py'), 'train', '--config', str(Path(args.config).resolve()), '--output', str(out), '--method', method, '--target', target, '--seed', str(seed), '--adapter-lr', str(lr)]
        print(shlex.join(cmd))
        planned.append(out / 'source.json')
        if args.execute:
            if (out / 'source.json').exists():
                raise FileExistsError(f'Use a fresh source grid directory: {out}')
            subprocess.run(cmd, check=True)
    if args.execute:
        write_json(root / 'records.json', {'planned_fits': len(planned), 'source_records': [os.path.relpath(p, root) for p in planned]})
    print(f'{len(planned)} source fits; ' + ('completed, ready for source-only selection' if args.execute else 'plan only; no training started'))
if __name__ == '__main__':
    main()
