"""Train corrected TRPO+ on three existing Gym v2 tasks, 40 seeds each."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent
PRESETS = ('walker_trpo_plus', 'hopper_trpo_plus', 'humanoid_trpo_plus')


def make_jobs(output, runs=40, seed_start=0, updates=488):
    return [dict(preset=preset, seed=seed, status='pending', command=[
        sys.executable, str(ROOT / 'reproduce.py'),
        '--preset', preset, '--backend', 'gym', '--trpo-kl-schedule', 'corrected',
        '--iterations', '488', '--updates', str(updates),
        '--seeds', str(seed), '--output', str(output / 'runs')])
        for preset in PRESETS for seed in range(seed_start, seed_start + runs)]


def check_kl(run, preset, updates):
    from reproduce import load_preset
    params = load_preset(preset)
    with (run / 'effective_kl.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != updates:
        raise ValueError('Incomplete effective KL trace')
    for k, row in enumerate(rows, 1):
        expected = params['max_kl'] + k * (params['max_kl_final'] - params['max_kl']) / 488
        if int(row['update']) != k or not math.isclose(float(row['effective_kl_bound']), expected,
                                                      rel_tol=0, abs_tol=1e-12):
            raise ValueError('Incorrect KL schedule at update {}'.format(k))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=40, help='Runs PER TASK; default 40 (120 total)')
    parser.add_argument('--seed-start', type=int, default=0)
    parser.add_argument('--updates', type=int, default=488, help='Early stop; schedule horizon remains 488')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dry-run', action='store_true', help='Show the plan without training or importing simulators')
    args = parser.parse_args()
    if args.runs < 1 or args.seed_start < 0 or args.seed_start + args.runs > 2**32:
        parser.error('Invalid seed range')
    if not 1 <= args.updates <= 488:
        parser.error('--updates must be in [1, 488]')
    name = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
    output = (args.output or ROOT / 'results' / ('corrected-v2-' + name)).resolve()
    jobs = make_jobs(output, args.runs, args.seed_start, args.updates)
    print('Corrected TRPO+ ONLY | Gym v2 | 3 tasks x {} seeds = {} runs'.format(args.runs, len(jobs)))
    if args.dry_run:
        print(json.dumps(jobs, indent=2))
        return 0

    # Use the existing environment. Never install dependencies or substitute v4.
    import gym
    import mujoco_py
    from reproduce import load_preset
    for preset in PRESETS:
        env = gym.make(load_preset(preset)['game'])
        env.close()
    output.mkdir(parents=True, exist_ok=False)
    print('Results: {}'.format(output), flush=True)
    report = dict(implementation='corrected', backend='gym', runs_per_task=args.runs,
                  updates=args.updates, schedule_horizon=488,
                  mujoco_version=mujoco_py.functions.mj_version(), jobs=jobs)

    def save():
        temporary = output / 'batch_status.tmp'
        temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temporary.replace(output / 'batch_status.json')

    save()
    try:
        for number, job in enumerate(jobs, 1):
            print('\n[{}/{}] {} seed={}'.format(number, len(jobs), job['preset'], job['seed']), flush=True)
            job['status'] = 'running'
            save()
            try:
                subprocess.run(job['command'], cwd=str(ROOT), check=True)
                run = output / 'runs' / job['preset'] / ('seed-' + str(job['seed']))
                check_kl(run, job['preset'], args.updates)
                job['status'] = 'completed'
            except Exception as error:
                job.update(status='failed', error=repr(error))
                print('FAILED: {}'.format(error), flush=True)
            save()
    finally:
        save()
    return 0 if all(job['status'] == 'completed' for job in jobs) else 1


if __name__ == '__main__':
    sys.exit(main())
