"""Train on sources, freeze LR choices, evaluate targets, or aggregate results."""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_MODULES_CACHE', str(Path('.cache/hf_modules').resolve()))
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.config import METHOD_IDS, DOMAINS, load_config, override_config

def parser():
    p = argparse.ArgumentParser(description='Fixed-subspace visual adaptation')
    sub = p.add_subparsers(dest='command', required=True)
    train = sub.add_parser('train', help='Source-only fitting; never evaluates the target')
    train.add_argument('--config', default='configs/default.yaml')
    train.add_argument('--output', required=True)
    train.add_argument('--method', choices=METHOD_IDS)
    train.add_argument('--seed', type=int)
    train.add_argument('--adapter-lr', type=float)
    train.add_argument('--dataset', choices=DOMAINS)
    train.add_argument('--data-path')
    train.add_argument('--target')
    train.add_argument('--sampler', choices=('fixed_subset', 'domain_balanced_full_coverage'))
    train.add_argument('--device', choices=('cpu', 'cuda'))
    evaluate = sub.add_parser('evaluate', help='Evaluate a source-selected checkpoint on its held-out target')
    evaluate.add_argument('--checkpoint', required=True)
    evaluate.add_argument('--output', required=True)
    evaluate.add_argument('--selection', help='Optional source-only three-seed LR freeze; checkpoint must be selected')
    evaluate.add_argument('--config', help='Optional matching-backbone config supplying portable asset paths')
    evaluate.add_argument('--data-path')
    evaluate.add_argument('--device', choices=('cpu', 'cuda'))
    selected = sub.add_parser('evaluate-selected', help='Evaluate only the three-seed cells selected by a source-only freeze')
    selected.add_argument('--selection', required=True)
    selected.add_argument('--output', required=True, help='Fresh directory for target receipts and records.json')
    selected.add_argument('--device', choices=('cpu', 'cuda'))
    select = sub.add_parser('select', help='Freeze three-seed source-only LR choices')
    select.add_argument('--records', required=True, help='JSON source index from run_source_grid.py')
    select.add_argument('--output', required=True)
    aggregate = sub.add_parser('aggregate', help='Aggregate complete four-target/three-seed target panels')
    aggregate.add_argument('--records', required=True, help='JSON list of target receipt paths')
    aggregate.add_argument('--output', required=True)
    return p

def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == 'train':
        from src.training import run_train
        cfg = override_config(load_config(args.config), method=args.method, seed=args.seed, adapter_lr=args.adapter_lr, dataset=args.dataset, data_path=args.data_path, target=args.target, sampler=args.sampler, device=args.device)
        result = run_train(cfg, args.output)
    elif args.command == 'evaluate':
        from src.training import run_evaluate
        result = run_evaluate(args.checkpoint, args.output, selection=args.selection, path_config=load_config(args.config) if args.config else None, device=args.device, data_path=args.data_path)
    elif args.command == 'evaluate-selected':
        from src.training import run_evaluate
        from src.utils import write_json
        freeze_path = Path(args.selection)
        freeze = json.loads(freeze_path.read_text())
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=False)
        paths = []
        for i, row in enumerate(freeze['selected_cells']):
            checkpoint = (freeze_path.parent / row['checkpoint_path']).resolve()
            target_file = output / f'target_{i:04d}.json'
            run_evaluate(checkpoint, target_file, selection=freeze_path, device=args.device)
            paths.append(target_file.name)
        write_json(output / 'records.json', paths)
        result = {'evaluated': len(paths), 'records': str(output / 'records.json')}
    elif args.command == 'select':
        from src.selection import freeze_source_selection
        result = freeze_source_selection(args.records, args.output)
    else:
        from src.selection import aggregate_targets
        from src.utils import write_json
        index = Path(args.records)
        names = json.loads(index.read_text())
        result = aggregate_targets([json.loads((index.parent / name).read_text()) for name in names])
        write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
if __name__ == '__main__':
    main()
