"""Exercise full-recipe engine prep and recovery with real CPU exports; only GPU/tools are doubled."""
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto

from get_ptq import experiments, manifest, quantize
from get_ptq.models.base import Stage, TensorSpec, three_stage_recipes

EXC = ('/decoder/lut/Gather', 'decoder.lut.weight')


@pytest.fixture
def prep(tmp_path, monkeypatch):
    class Backbone(torch.nn.Module):
        def forward(self, image):
            return image + 1, image * 2

    class Head(torch.nn.Module):
        def forward(self, f0, f1):
            return ((f0 + f1) > 0).to(torch.int32)

    class Lookup(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lut = torch.nn.Embedding(2, 2)
        def forward(self, tokens):
            return self.lut(tokens)

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = Lookup()

        def forward(self, tokens):
            return self.decoder(tokens)

    image = TensorSpec('image', (1, 4))
    token = TensorSpec('tokens', (1, 4), 'int32', (0, 1))
    stages = [Stage('backbone', Backbone(), [image], [TensorSpec('f0', (1, 4)), TensorSpec('f1', (1, 4))]),
              Stage('head', Head(), [TensorSpec('f0', (1, 4)), TensorSpec('f1', (1, 4))], [token]),
              Stage('decoder', Decoder(), [token], [TensorSpec('score', (1, 4, 2))], EXC)]
    adapter = types.SimpleNamespace(stages=stages, stage_names=[s.name for s in stages], input_spec=image)
    builds = []
    trt = types.ModuleType('get_ptq.trt_engine')
    def build(src, out, prec):
        builds.append((src, prec))
        Path(out).write_bytes(b'test-engine')
    trt.build_engine = build
    trt.dump_layer_precisions = lambda *a: None
    trt.layer_precision_counts = lambda *a: {}
    trt.mb = lambda p: Path(p).stat().st_size / 1e6
    monkeypatch.setitem(sys.modules, 'get_ptq.trt_engine', trt)
    monkeypatch.setattr(experiments, 'modelopt_fp16', lambda src, cal, **kw: shutil.copyfile(src, cal))
    monkeypatch.setattr(experiments, 'modelopt_int8', lambda src, cal, out, **kw: shutil.copyfile(src, out))
    def run(configs):
        return experiments._prepare_engines(adapter, configs, str(tmp_path/'onnx'), str(tmp_path/'engines'),
            str(tmp_path/'calib'), np.ones((3, 4), np.float32), 'max', lambda *a: None, device='cpu')
    return run, builds


def test_full_nine_recipe_prep_extends_smoke_and_reuses_valid_cache(prep):
    run, builds = prep
    recipes = three_stage_recipes()
    run({k: recipes[k] for k in ('fp32', 'fp16', 'int8_all')})
    assert len(builds) == 9
    engines, info = run(recipes)
    assert len(builds) == len(engines) == len(info) == 12
    run(recipes)
    assert len(builds) == 12


def test_failed_lut_conversion_is_not_sealed_or_reused(prep, tmp_path, monkeypatch):
    run, builds = prep
    calls = []
    def convert(src, cal, out, **kw):
        shutil.copyfile(src, out)
        if 'decoder' in src:
            calls.append(out)
            if len(calls) == 1:
                m = onnx.load(out)
                next(i for i in m.graph.initializer if i.name == EXC[1]).data_type = TensorProto.FLOAT16
                onnx.save(m, out)
    monkeypatch.setattr(experiments, 'modelopt_int8', convert)
    recipe = {'mixed': ('mixed', 'int8_fp16', 'int8_fp16', 'int8_fp16')}
    with pytest.raises(RuntimeError, match='was lowered'):
        run(recipe)
    bad = Path(calls[0])
    assert not bad.exists(), 'rejected graph must not survive as a cache candidate'
    assert not Path(str(bad)+'.sha256').exists(), 'rejected graph must never receive a seal'
    run(recipe)
    assert len(calls) == 2, 'retry must convert again rather than reuse rejected bytes'


def test_modelopt_intermediates_cannot_collide_with_cached_siblings(tmp_path, monkeypatch):
    src = tmp_path/'source.onnx'
    m = onnx.helper.make_model(onnx.helper.make_graph([
        onnx.helper.make_node('Relu', ['x'], ['y'], name='relu')], 'g',
        [onnx.helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])],
        [onnx.helper.make_tensor_value_info('y', TensorProto.FLOAT, [1])]))
    onnx.save(m, src)
    sibling = tmp_path/'protected.engine'
    sibling.write_bytes(b'keep')
    def tool(cmd, **kw):
        given = Path(cmd[cmd.index('--onnx_path')+1])
        (given.parent/'protected.engine').write_bytes(b'overwritten')
        shutil.copyfile(given, cmd[cmd.index('--output_path')+1])
        return subprocess.CompletedProcess(cmd, 0, '', '')
    monkeypatch.setattr(quantize.subprocess, 'run', tool)
    quantize.modelopt_int8(str(src), 'unused.npy', str(tmp_path/'out.onnx'))
    assert sibling.read_bytes() == b'keep'


def test_work_lock_released_after_exception_and_process_death(tmp_path):
    root = str(Path(manifest.__file__).resolve().parent.parent)
    script = "from get_ptq.manifest import acquire_run_lock; import os,sys;\nwith acquire_run_lock(sys.argv[1]):\n print('locked',flush=True); os._exit(9)"
    with pytest.raises(ValueError):
        with manifest.acquire_run_lock(str(tmp_path)):
            raise ValueError('failed prep')
    p = subprocess.run([sys.executable, '-c', script, str(tmp_path)], env={**os.environ, 'PYTHONPATH':root},
                       capture_output=True, text=True)
    assert p.returncode == 9 and 'locked' in p.stdout
    with manifest.acquire_run_lock(str(tmp_path)):
        child = subprocess.run([sys.executable, '-c', script, str(tmp_path)], env={**os.environ, 'PYTHONPATH':root},
                               capture_output=True, text=True)
        assert child.returncode != 9 and 'in use by another run' in child.stderr


def test_conversion_policy_changes_cache_identity(tmp_path):
    (tmp_path/'get_ptq/models').mkdir(parents=True)
    for f in ('quantize.py','trt_engine.py','data.py','experiments.py'):
        (tmp_path/'get_ptq'/f).write_text('old')
    old = manifest.deployment_source_sha256(str(tmp_path))
    (tmp_path/'get_ptq/experiments.py').write_text('new conversion policy')
    assert manifest.deployment_source_sha256(str(tmp_path)) != old


@pytest.mark.parametrize('where', ['input', 'output'])
def test_external_tensor_data_is_rejected_before_cache_publication(tmp_path, monkeypatch, where):
    weights = onnx.numpy_helper.from_array(np.ones((2,), np.float32), 'weights')
    m = onnx.helper.make_model(onnx.helper.make_graph([
        onnx.helper.make_node('Add', ['x', 'weights'], ['y'], name='add')], 'g',
        [onnx.helper.make_tensor_value_info('x', TensorProto.FLOAT, [2])],
        [onnx.helper.make_tensor_value_info('y', TensorProto.FLOAT, [2])], [weights]))
    src = tmp_path/'source.onnx'
    onnx.save(m, src, save_as_external_data=where == 'input', all_tensors_to_one_file=True,
              location='weights.data', size_threshold=0)
    called = []
    def tool(cmd, **kw):
        called.append(cmd)
        out = cmd[cmd.index('--output_path')+1]
        onnx.save(m, out, save_as_external_data=True, all_tensors_to_one_file=True,
                  location='converted.data', size_threshold=0)
        return subprocess.CompletedProcess(cmd, 0, '', '')
    monkeypatch.setattr(quantize.subprocess, 'run', tool)
    with pytest.raises(RuntimeError, match='external ONNX tensor data is unsupported'):
        quantize.modelopt_int8(str(src), 'unused.npy', str(tmp_path/'out.onnx'))
    assert len(called) == (where == 'output')
    assert not (tmp_path/'out.onnx').exists()
    assert not list(tmp_path.glob('.modelopt-*'))


def test_fp16_selection_policy_is_recorded_separately_from_int8_ranges(prep, monkeypatch):
    run, _ = prep
    _, info = run(three_stage_recipes())
    fp16 = info[info.precision == 'fp16'].set_index('part').fp16_selection_samples
    assert fp16.to_dict() == {'backbone': 1, 'head': 3, 'decoder': 1}
    assert (info[info.precision.str.startswith('int8')].int8_calibration_samples == 3).all()
    # Policy used in build identity records actual train count (three here, up to 64 on cluster).
    stages = [types.SimpleNamespace(name='head', inputs=[1, 2]), types.SimpleNamespace(name='decoder', inputs=[1])]
    adapter = types.SimpleNamespace(identity=lambda: {}, stages=[
        Stage(s.name, torch.nn.Identity(), [TensorSpec(f'x{i}', (1,)) for i in s.inputs], []) for s in stages])
    monkeypatch.setattr(manifest, '_versions', lambda: {})
    monkeypatch.setattr(manifest, '_gpu', lambda: {})
    ident = manifest.build_identity(adapter, list(range(64)), 'max', 0, 17, 64, {})
    assert ident['calibration']['fp16_selection']['samples_by_stage'] == {'head': 8, 'decoder': 1}
    assert ident['calibration']['n'] == 64


def test_actual_gss_decoder_export_has_exactly_one_protected_gather(tmp_path):
    from get_ptq.models.gss_arch.dalle import Decoder
    from get_ptq.models.gss_arch.postprocess import GSSDecoderStage
    # Complete architecture with smaller widths/grid; no claim about pretrained accuracy.
    module = GSSDecoderStage(Decoder(n_init=8, n_hid=64, n_blk_per_group=1, vocab_size=8),
                             out_size=(16, 16)).eval()
    path = str(tmp_path/'decoder.onnx')
    stage = Stage('decoder', module, [TensorSpec('tokens', (1, 1, 2, 2), 'int32', (0, 7))],
                  [TensorSpec('score', (1, 1, 16, 16))], EXC)
    quantize.export_stage_onnx(stage, path)
    nodes = [n for n in onnx.load(path).graph.node if n.op_type == 'Gather']
    assert len(nodes) == 1 and nodes[0].name == EXC[0] and nodes[0].input[0] == EXC[1]
    quantize.verify_fp32_exceptions(path, EXC)
