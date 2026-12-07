#!/usr/bin/env python3
"""Run CovRAG inference; pass extra Hydra overrides after --."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def nonnegative(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError('must be nonnegative')
    return value


def path_override(key, value):
    # Quote for Hydra, not for the shell: subprocess/exec receives an argv list.
    return key + '=' + json.dumps(str(Path(value).expanduser().resolve()))


def merge(overrides, extra):
    result = list(overrides)
    for arg in extra:
        if '=' not in arg or arg.startswith('--'):
            raise ValueError(f'Expected Hydra key=value override, got {arg!r}')
        key = arg.split('=', 1)[0].lstrip('+~')
        result = [old for old in result if old.split('=', 1)[0].lstrip('+~') != key]
        result.append(arg)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='realestate10k', choices=['realestate10k', 'dl3dv'])
    p.add_argument('--mode', default='infer', choices=['infer'])
    p.add_argument('--data-root', help='Prepared dataset root. Required for RealEstate10K. Omit for the three DL3DV demo scenes.')
    p.add_argument('--checkpoint', type=Path, help='Trusted local inference checkpoint. Omit to download the released weights.')
    p.add_argument('--output-dir', '--output_dir', required=True)
    p.add_argument('--gpus', help='Comma-separated CUDA device IDs; otherwise honor CUDA_VISIBLE_DEVICES')
    p.add_argument('--name')
    p.add_argument('--seed', type=nonnegative, default=0)
    p.add_argument('--num-samples', '--num_samples', type=positive,
                   help='Number of videos (default: 3 for the demo, 1 for a prepared dataset)')
    p.add_argument('--version', type=int, choices=[1, 2],
                   help='RealEstate10K loop direction: 1 starts backward (default), 2 starts forward')
    p.add_argument('--n-frames', '--n_frames', type=positive)
    p.add_argument('--context-length', '--context_length', type=positive)
    p.add_argument('--batch-size', type=int, choices=[1], help='Inference batch size')
    p.add_argument('--num-workers', type=nonnegative)
    p.add_argument('--wandb-mode', choices=['offline', 'online', 'disabled'], default='offline')
    p.add_argument('--wandb-entity')
    p.add_argument('--debug', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='Print command JSON without importing the model')
    p.add_argument('--print-config', action='store_true', help='Compose and print resolved Hydra config only')
    p.add_argument('overrides', nargs=argparse.REMAINDER, help='Additional Hydra overrides after --')
    a = p.parse_args()
    demo = a.data_root is None
    realestate = a.dataset == 'realestate10k'
    if a.gpus and (not re.fullmatch(r'\d+(,\d+)*', a.gpus) or len(set(a.gpus.split(','))) != len(a.gpus.split(','))):
        p.error('--gpus must list distinct IDs, e.g. 0,1')
    preview = a.dry_run or a.print_config
    extra = a.overrides[1:] if a.overrides[:1] == ['--'] else a.overrides
    override_keys = {item.split('=', 1)[0].lstrip('+~') for item in extra}
    if realestate and demo and 'demo_inputs' not in override_keys:
        p.error('RealEstate10K requires --data-root pointing to a DFoT-preprocessed test split '
                '(the directory containing test_256/ and test_poses/).')
    default_checkpoint = a.checkpoint is None
    filename = 'covrag_re10k.ckpt' if realestate else 'covrag_dl3dv10k.ckpt'
    checkpoint = a.checkpoint or ROOT / 'checkpoints' / filename
    checkpoint = checkpoint.expanduser().resolve()
    if not default_checkpoint and not checkpoint.is_file():
        p.error(f'Checkpoint file not found: {checkpoint}')
    if a.wandb_mode == 'online' and not a.wandb_entity:
        p.error('--wandb-entity is required with --wandb-mode online')
    if not realestate and a.version is not None:
        p.error('--version selects the RealEstate10K loop direction')
    args = [f'dataset={a.dataset}', 'algorithm=dfot_video_pose', 'experiment=video_generation',
            'recipe_common=inference', f'recipe={a.dataset}_infer',
            '+name=' + json.dumps(a.name or f'covrag_{a.dataset}_infer'),
            path_override('hydra.run.dir', a.output_dir), path_override('+checkpoint_path', checkpoint)]
    if demo:
        n_frames = 41 if realestate else 300
        if a.n_frames not in (None, n_frames) or a.version not in (None, 2):
            p.error(f'The demo trajectories use {n_frames} frames and fixed camera paths')
        if a.num_samples is not None and a.num_samples > 3:
            p.error('There are three demo scenes. Use --data-root for more samples.')
        name = 'realestate10k' if realestate else 'dl3dv10k'
        folder = ROOT / 'checkpoints' / 'examples' / name
        args += [path_override('+demo_inputs', folder), 'algorithm.save_retrieval_info=false']
        if realestate:
            args.append('dataset.loop_closing_augmentation_version=2')
    else:
        if not Path(a.data_root).expanduser().is_dir():
            p.error('--data-root must be an existing prepared dataset directory')
        if a.wandb_mode == 'disabled' or a.debug:
            p.error('Prepared dataset video saving requires logging; use --wandb-mode offline.')
        args.append(path_override('dataset.save_dir', a.data_root))
    if a.wandb_entity:
        args += ['wandb.entity=' + json.dumps(a.wandb_entity)]
    if a.wandb_mode != 'offline':
        args += [f'wandb.mode={a.wandb_mode}']
    if a.n_frames is not None:
        args.append(f'dataset.n_frames={a.n_frames}')
    if a.context_length is not None:
        args.append(f'algorithm.tasks.prediction.sliding_context_len={a.context_length}')
    if a.version is not None and not demo:
        args.append(f'dataset.loop_closing_augmentation_version={a.version}')
    if demo or a.num_samples is not None:
        count = a.num_samples or 3
        args += [f'experiment.validation.limit_batch={count}', f'algorithm.logging.max_num_videos={count}']
    if a.seed:
        args.append(f'algorithm.logging.deterministic={a.seed}')
    if a.batch_size is not None:
        args.append(f'experiment.validation.batch_size={a.batch_size}')
    if a.num_workers is not None:
        args.append(f'experiment.validation.data.num_workers={a.num_workers}')
    if a.debug:
        args.append('debug=true')
    try:
        args = merge(args, extra)
    except ValueError as exc:
        p.error(str(exc))
    command = [sys.executable, '-u', str(ROOT / 'tools/seed_entry.py'), *args]
    if a.print_config:
        command += ['--cfg', 'job', '--resolve']
    if a.dry_run:
        print(json.dumps({'cwd': str(ROOT), 'overrides': args, 'command': command,
                          'seed': a.seed, 'gpus': a.gpus}, indent=2))
        return
    if not preview:
        if default_checkpoint and 'checkpoint_path' not in override_keys and not checkpoint.is_file():
            from huggingface_hub import hf_hub_download

            hf_hub_download('zoomkinseok/CovRAG-Checkpoints', checkpoint.name, local_dir=checkpoint.parent)
        if demo and 'demo_inputs' not in override_keys:
            from tools.prepare_dl3dv_demo import prepare_dl3dv_demo

            try:
                prepare_dl3dv_demo(folder)
            except RuntimeError as exc:
                p.exit(1, f'{exc}\n')
    env = dict(os.environ, COVRAG_SEED=str(a.seed), WANDB_MODE=a.wandb_mode,
               PYTHONDONTWRITEBYTECODE='1')
    if a.gpus is not None:
        env['CUDA_VISIBLE_DEVICES'] = a.gpus
    os.chdir(ROOT)
    os.execve(sys.executable, command, env)


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    main()
