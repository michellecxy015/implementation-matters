"""Run the released PPO/TRPO trainer with explicit seeds and backend versions."""
import argparse
import ast
import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'src/cox')]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp/matplotlib'))


def load_preset(name):
    """Read PARAMS without executing the original config's directory creation."""
    params = json.loads((ROOT / 'src/MuJoCo.json').read_text())
    tree = ast.parse((ROOT / 'configs' / (name + '.py')).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == 'PARAMS' for t in node.targets
        ):
            for key, value in zip(node.value.keys, node.value.values):
                # The release repeats a fixed hyperparameter 40 times for trials.
                if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Mult):
                    value = value.left
                values = ast.literal_eval(value)
                if any(v != values[0] for v in values):
                    raise ValueError('Preset contains a grid, not one configuration')
                params[ast.literal_eval(key)] = values[0]
            return params
    raise ValueError('PARAMS not found in preset')


def run(args, seed):
    import dill
    import numpy as np
    import torch
    from cox.store import Store, schema_from_dict
    from policy_gradients.agent import Trainer

    params = load_preset(args.preset)
    params['trpo_kl_schedule'] = getattr(args, 'trpo_kl_schedule', 'released')
    if params['trpo_kl_schedule'] not in ('released', 'corrected'):
        raise ValueError('trpo_kl_schedule must be released or corrected')
    if params['trpo_kl_schedule'] == 'corrected' and params['mode'] != 'trpo':
        raise ValueError('--trpo-kl-schedule corrected requires a TRPO/TRPO+ preset')
    original_game = params['game']
    if args.backend == 'gymnasium':
        params['game'] = original_game.replace('-v2', '-v4')
    params.update(env_backend=args.backend, seed=seed, cpu=True)
    if args.iterations is not None:
        params['train_steps'] = args.iterations
    updates = args.updates or params['train_steps']
    if not 1 <= updates <= params['train_steps']:
        raise ValueError('--updates must be between 1 and --iterations')
    out = args.output.resolve() / args.preset / f'seed-{seed}'
    out.mkdir(parents=True, exist_ok=False)
    params['out_dir'] = str(out)
    (out / 'config.json').write_text(json.dumps(params, indent=2) + '\n')
    packages = ['torch', 'numpy', 'gym', 'mujoco-py', 'gymnasium', 'mujoco', 'pandas', 'tables',
                'dill', 'tensorboardX', 'matplotlib', 'scikit-learn']
    versions = {}
    for p in packages:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pass
    sources = [*sorted((ROOT / 'src/policy_gradients').glob('*.py')),
               ROOT / 'configs' / (args.preset + '.py'), ROOT / 'src/MuJoCo.json',
               Path(__file__), ROOT / 'src/cox/cox/store.py']
    manifest = dict(preset=args.preset, seed=seed, original_game=original_game,
                    actual_game=params['game'], backend=args.backend,
                    requested_updates=updates, schedule_iterations=params['train_steps'],
                    trpo_kl_schedule=params['trpo_kl_schedule'],
                    kl_schedule_timing='advance before each update; early stopping preserves the full horizon',
                    python=sys.version, platform=platform.platform(), packages=versions,
                    strict_paper_reproduction=False,
                    source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sources})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rewards = []
    trainer = None
    store = None
    kl_trace = None
    start = time.monotonic()
    print(f'{args.preset}, seed={seed}, {params["game"]}, updates={updates}: {out}', flush=True)
    with (out / 'train.log').open('w', buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                store = Store(str(out), exp_id='cox')
                store.add_table('metadata', schema_from_dict(params)).append_row(params)
                trainer = Trainer.agent_from_params(params, store=store)
                if params['mode'] == 'trpo':
                    kl_trace = (out / 'effective_kl.csv').open('w', buffering=1)
                    kl_trace.write('update,effective_kl_bound\n')
                for i in range(updates):
                    print(f'Step {i}', flush=True)
                    reward = float(trainer.train_step())
                    if kl_trace is not None:
                        kl_trace.write(f'{i + 1},{trainer.params.LAST_TRPO_KL:.17g}\n')
                    if not np.isfinite(reward) or not all(
                        torch.isfinite(p).all() for m in [trainer.policy_model, trainer.val_model]
                        for p in m.parameters()
                    ):
                        raise FloatingPointError('Non-finite reward or model parameters')
                    rewards.append(reward)
                    if (i + 1) % 10 == 0 or i + 1 == updates:
                        print(f'  {args.preset} seed={seed}: {i+1}/{updates}, reward={reward:.1f}',
                              file=sys.__stdout__, flush=True)
                # Includes optimizer state; not an exact-resume checkpoint of simulator/RNG.
                torch.save(dict(policy_model=trainer.policy_model.state_dict(),
                                val_model=trainer.val_model.state_dict(),
                                policy_opt=trainer.POLICY_ADAM.state_dict(),
                                val_opt=trainer.val_opt.state_dict(),
                                completed_updates=len(rewards), params=params), out / 'model.pt')
                with (out / 'normalizers.pkl').open('wb') as f:
                    dill.dump([dict(state_filter=e.state_filter, reward_filter=e.reward_filter)
                               for e in trainer.envs], f)
                metrics = store['optimization'].df
                if not np.isfinite(metrics.to_numpy(dtype=float)).all():
                    raise FloatingPointError('Non-finite optimization metrics')
                metrics.insert(0, 'update', np.arange(1, len(metrics) + 1))
                metrics.insert(1, 'training_env_steps', metrics['update'] * params['t'])
                metrics.to_csv(out / 'metrics.csv', index=False)
                summary = dict(status='completed', completed_updates=len(rewards),
                               trpo_kl_schedule=params['trpo_kl_schedule'],
                               training_env_steps=len(rewards) * params['t'],
                               extra_diagnostic_rollouts=params['advanced_logging'],
                               initial_rollout_reward=rewards[0],
                               final_5_training_rewards_mean=float(np.mean(rewards[-5:])),
                               elapsed_seconds=time.monotonic()-start,
                               metric='Mean undiscounted completed-episode training return; not held-out evaluation',
                               strict_paper_reproduction=False)
                (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
            except BaseException as error:
                (out / 'failure.json').write_text(json.dumps(dict(
                    error=repr(error), completed_updates=len(rewards)), indent=2) + '\n')
                raise
            finally:
                if kl_trace is not None:
                    kl_trace.close()
                if trainer is not None:
                    for env in trainer.envs:
                        env.env.close()
                if store is not None:
                    store.tensorboard.close()
                    store.close()
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset', choices=sorted(p.stem for p in (ROOT/'configs').glob('*.py')),
                        default='hopper_ppo')
    parser.add_argument('--backend', choices=['gymnasium', 'gym'], default='gymnasium',
                        help='gymnasium explicitly selects v4; gym retains the original v2 ID')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--iterations', type=int, help='Total schedule horizon (release default: 488)')
    parser.add_argument('--updates', type=int,
                        help='Stop early without shortening the learning-rate/KL schedule')
    parser.add_argument('--trpo-kl-schedule', choices=['released', 'corrected'], default='released',
                        help='released preserves the fixed effective KL; corrected writes the schedule to optimizer parameters')
    parser.add_argument('--output', type=Path, default=ROOT/'results/reproduction')
    args = parser.parse_args()
    if args.iterations is not None and args.iterations < 1:
        parser.error('--iterations must be positive')
    if args.updates is not None and args.updates < 1:
        parser.error('--updates must be positive')
    for seed in args.seeds:
        run(args, seed)


if __name__ == '__main__':
    main()
