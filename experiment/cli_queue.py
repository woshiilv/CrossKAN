"""Run the unstarted review experiments. Each validation search has one owner."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import sys
import traceback

import torch

import costs
import deep
import optimizers
import stages
import winter_validation

OUT = stages.OUT
ORIGINAL = ('ASU', 'electricity', 'ALA', 42)


def batches():
    yield 'profile', ()
    yield 'season', ()
    # Establish matched CrossLinear/MLP/spline and lightweight controls early.
    for arm in ['M2', 'M4', 'M5', 'DLinear']:
        for dataset, target in stages.TASKS:
            yield 'grid', (dataset, target, arm)
    for dataset, target in stages.TASKS:
        if (dataset, target) != ORIGINAL[:2]:
            yield 'ala_shared', (dataset, target)
    for method in optimizers.NAMES:
        if method != ORIGINAL[2]:
            yield 'optimizer', ('ASU', 'electricity', method, 42)
    for arm in deep.NAMES:
        if arm != 'DLinear':
            for dataset, target in stages.TASKS:
                yield 'grid', (dataset, target, arm)
    for seed in stages.SEEDS:
        if seed != 42:
            for method in optimizers.NAMES:
                yield 'optimizer', ('ASU', 'electricity', method, seed)


def execute(kind, args):
    if kind == 'profile':
        costs.run()
    elif kind == 'season':
        winter_validation.run()
    elif kind == 'grid':
        ds, target, arm = args
        cfg = stages.search(ds, target, 'grid', 42, arm)
        for seed in stages.SEEDS:
            stages.fixed_fit(ds, target, arm, seed, 'grid_models', cfg)
    else:
        ds, target = args[:2]
        method, seed = args[2:] if kind == 'optimizer' else ('ALA', 42)
        cfg = stages.search(ds, target, method, seed)
        seeds = [seed] if kind == 'optimizer' else stages.SEEDS
        for fit_seed in seeds:
            stages.fixed_fit(ds, target, 'M6', fit_seed, 'optimizer_models/' + method, cfg)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('--include-original', action='store_true',
                        help='Include the seed-42 electricity ALA search in a single-worker run.')
    parser.add_argument('--jobs-file', type=Path, help='Ordered list of assigned job names on a secondary GPU.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    folder = OUT / 'cli_status'
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'worker.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = list(batches())
    if args.include_original:
        jobs.insert(0, ('optimizer', ORIGINAL))
    if args.jobs_file:
        names=json.loads(args.jobs_file.read_text())
        by_name={'_'.join(map(str,(kind,*params))):(kind,params) for kind,params in jobs}
        if not names or len(set(names))!=len(names) or any(name not in by_name for name in names):
            raise ValueError('Invalid or duplicate assigned job')
        jobs=[by_name[name] for name in names]
    failures = []
    for kind, params in jobs:
        name = '_'.join(map(str, (kind, *params)))
        path = folder / (name + '.json')
        prior = json.loads(path.read_text()) if path.exists() else {}
        if prior.get('state') == 'complete':
            continue
        rec = dict(job=name, state='running', started=dt.datetime.now(dt.timezone.utc).isoformat(),
                   device=torch.cuda.get_device_name(0), pid=os.getpid())
        if prior.get('state')=='running' and prior.get('pid')==os.getpid():
            rec['started']=prior['started']
        stages.write_json(path, rec)
        print('START', name, flush=True)
        try:
            execute(kind, params)
            rec['state'] = 'complete'
        except Exception:
            rec.update(state='failed', traceback=traceback.format_exc())
            failures.append(name)
            print(rec['traceback'], file=sys.stderr, flush=True)
            torch.cuda.empty_cache()
        rec['finished'] = dt.datetime.now(dt.timezone.utc).isoformat()
        stages.write_json(path, rec)
        print(rec['state'].upper(), name, flush=True)
    if failures:
        raise RuntimeError(f'Failed groups: {failures}')


if __name__ == '__main__':
    main()
