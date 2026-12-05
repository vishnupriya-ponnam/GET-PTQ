#!/usr/bin/env python3
"""One configuration for GSS/GMS/GET smoke, full evaluation, training and figures.
Planning is CPU-only. Execution delegates to existing production CLIs.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('bus', 'busi', 'glas', 'kvasir-instrument')
RECIPES = ('fp32', 'fp16', 'int8_all', 'int8_enc', 'int8_etn', 'int8_dec',
           'mix_vae8_etn16', 'mix_enc8_fp16', 'mix_int8_fp16')


def load_config(path, seed=None):
    c = json.loads(Path(path).read_text())
    if c.get('model') not in ('get', 'gms', 'gss') or c.get('dataset') not in DATASETS:
        raise ValueError('Choose model get/gms/gss and a supported dataset')
    if seed is not None:
        c['seed'] = seed
    if type(c.get('seed', 0)) is not int or c.get('seed', 0) < 0:
        raise ValueError('seed must be a nonnegative integer')
    if type(c.get('n_calib', 64)) is not int or c.get('n_calib', 64) < 1:
        raise ValueError('n_calib must be positive')
    if c.get('calib_method', 'max') not in ('max', 'entropy'):
        raise ValueError('calib_method must be max or entropy')
    if c.get('int8_variant', 'none') not in ('none', 'concat_aware'):
        raise ValueError('Unknown INT8 variant')
    for field, allowed in [('eval_policy', ('v1', 'v2')), ('timing_protocol', ('v1', 'v2')),
                           ('stream', ('default', 'private'))]:
        if c.get(field) is not None and c[field] not in allowed:
            raise ValueError(f'Invalid {field}')
    tag = c.get('run_tag', 'reproduction')
    if not isinstance(tag, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', tag):
        raise ValueError('run_tag must contain only letters, digits, underscore or hyphen')
    configs = c.get('configs', list(RECIPES))
    if not isinstance(configs, list) or not configs or set(configs) - set(RECIPES):
        raise ValueError('configs must be a nonempty list of supported recipe names')
    return c


def paths(c, root=ROOT):
    model, ds = c['model'], c['dataset']
    get = Path(c['get_root']).expanduser().resolve()
    data = get / 'Dataset' / ds
    prefix = 'kvasir' if ds == 'kvasir-instrument' else ds
    split = Path(c['split_file']).expanduser().resolve() if c.get('split_file') else data / f'{prefix}_train_test_names.pkl'
    assets = Path(c.get('assets_dir', get.parent / 'gss_assets')).expanduser().resolve()
    code = Path(c['gms_root']).expanduser().resolve() if model == 'gms' else get
    vae = Path(c['vae_checkpoint']).expanduser().resolve() if c.get('vae_checkpoint') else (
        assets / 'decoder.pkl' if model == 'gss' else get / 'SD-VAE-weight/768-v-ema-first-stage-VAE.ckpt')
    ckpt = Path(c['checkpoint']).expanduser().resolve() if c.get('checkpoint') else (
        root / 'checkpoints/gss' / ds / f'gss_{ds}_best.pth' if model == 'gss' else None)
    label = f"{ds}_{c.get('int8_variant', 'none')}_seed{c.get('seed', 0)}_{c.get('run_tag', 'reproduction')}"
    return dict(data=data, split=split, assets=assets, code=code, vae=vae, ckpt=ckpt,
                work=root / 'work' / model / label, out=root / 'results' / model / label)


def build_command(c, action, root=ROOT, results=None):
    p = paths(c, root)
    if action in ('train', 'resume'):
        if c['model'] != 'gss':
            raise ValueError('Training here is the medical GSS adaptation; use upstream training for GET/GMS')
        cmd = [sys.executable, str(root / 'scripts/train_gss.py'), '--dataset', c['dataset'],
               '--data_dir', str(p['data']), '--split_file', str(p['split']),
               '--dalle_dir', str(p['assets']), '--pretrained_backbone',
               str(p['assets'] / 'resnet50_v1c-2cccc1ad.pth'), '--out_dir',
               str(root / 'checkpoints/gss' / c['dataset']), '--epochs', str(c.get('epochs', 400)),
               '--seed', '0']
        if action == 'resume' or c.get('resume'):
            cmd += ['--resume']
        return cmd, p
    if action == 'figures':
        if results is None:
            raise ValueError('--results is required for figures (choose smoke or full results explicitly)')
        return [sys.executable, str(root / 'scripts/regenerate_figures.py'), '--out',
                str(Path(results).resolve()), '--data_dir', str(p['data']), '--dataset', c['dataset']], p
    if action not in ('smoke', 'full'):
        raise ValueError(f'Unknown action: {action}')
    out = Path(str(p['out']) + '_smoke2') if action == 'smoke' else p['out']
    cmd = [sys.executable, str(root / 'scripts/run_experiments.py'), '--model', c['model'],
           '--dataset', c['dataset'], '--data_dir', str(p['data']), '--split_file', str(p['split']),
           '--vae_ckpt', str(p['vae']), '--out', str(out), '--work_dir', str(p['work']),
           '--seed', str(c.get('seed', 0)), '--n_calib', str(c.get('n_calib', 64)),
           '--calib_method', c.get('calib_method', 'max'), '--int8_variant', c.get('int8_variant', 'none'),
           '--eval_policy', c.get('eval_policy') or ('v2' if c['model'] == 'gss' else 'v1'),
           '--timing_protocol', c.get('timing_protocol', 'v1'), '--stream', c.get('stream', 'default'),
           '--configs', *c.get('configs', RECIPES)]
    if c['model'] in ('get', 'gms'):
        cmd += ['--code_root', str(p['code'])]
    if p['ckpt'] is not None:
        cmd += ['--ckpt', str(p['ckpt'])]
    if c['model'] == 'gss':
        cmd += ['--gss_stage_layout', 'three_stage']
    if action == 'smoke':
        cmd += ['--max_test', '2']
    p['out'] = out
    return cmd, p


def preflight(c, gpu=False):
    p = paths(c)
    from importlib.util import find_spec
    missing = [name for name in ('torch', 'onnx', 'numpy', 'pandas', 'scipy', 'cv2', 'yaml',
                                  'einops', 'omegaconf', 'matplotlib', 'onnxruntime', 'modelopt') if find_spec(name) is None]
    if missing:
        raise RuntimeError('Missing dependencies: ' + ', '.join(missing))
    if gpu:
        import torch
        import tensorrt
        if not torch.cuda.is_available() or torch.version.cuda is None:
            raise RuntimeError('CUDA-enabled PyTorch and a visible NVIDIA GPU are required')
        print('GPU:', torch.cuda.get_device_name(0), 'TensorRT:', tensorrt.__version__)
    from get_ptq.data import check_dataset
    ids = check_dataset(None, c['dataset'], str(p['data']), str(p['split']))
    if len(ids['train']) < c.get('n_calib', 64):
        raise ValueError('Calibration count exceeds the available training pool')
    for path in (p['vae'], p['ckpt']):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    print(json.dumps({'model': c['model'], 'dataset': c['dataset'],
                      'train': len(ids['train']), 'test': len(ids['test']),
                      'paths': {k: str(v) for k, v in p.items()}}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--action', choices=('preflight', 'train', 'resume', 'smoke', 'full', 'figures'), required=True)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--results')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--require-gpu', action='store_true')
    a = ap.parse_args()
    c = load_config(a.config, a.seed)
    sys.path.insert(0, str(ROOT))
    if a.action == 'preflight':
        if a.dry_run:
            print(json.dumps({k: str(v) for k, v in paths(c).items()}, indent=2)); return
        preflight(c, a.require_gpu); return
    cmd, p = build_command(c, a.action, root=ROOT, results=a.results)
    print(shlex.join(cmd), flush=True)
    if a.dry_run:
        return
    if a.action in ('smoke', 'full'):
        if p['out'].exists() and any(p['out'].iterdir()):
            raise RuntimeError(f'Refusing to overwrite existing results: {p["out"]}. Inspect or choose a new run_tag.')
        preflight(c, gpu=True)
    elif a.action in ('train', 'resume'):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Run training on an allocated GPU node')
        ckptdir = ROOT / 'checkpoints/gss' / c['dataset']
        if a.action == 'train' and not c.get('resume') and ckptdir.exists() and any(ckptdir.iterdir()):
            raise RuntimeError('Existing training directory: use resume, or deliberately back it up first')
        if (a.action == 'resume' or c.get('resume')) and not (ckptdir / 'resume_latest.pt').is_file():
            raise FileNotFoundError(ckptdir / 'resume_latest.pt')
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
