"""Saved prediction IDs must survive CSV loading and real figure rendering."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image


@pytest.mark.parametrize('case_id', ['116', '000130', 'benign_130'])
def test_saved_numeric_ids_render_without_inference(tmp_path, case_id):
    from get_ptq import figures

    data = tmp_path/'data'
    (data/'images').mkdir(parents=True)
    out = tmp_path/'out'
    out.mkdir()
    Image.new('RGB', (224, 224), 'gray').save(data/'images'/f'{case_id}.png')
    mask = np.zeros((1, 224, 224), np.uint8)
    mask[:, 50:100, 50:100] = 1
    packed = np.packbits(mask, axis=-1)
    np.savez_compressed(out/'predictions.npz', names=np.array([case_id]), gt=packed,
                        fp32=packed, int8_all=packed)
    pd.DataFrame([{'config': config, 'name': case_id, 'dice': 1.0, 'iou': 1.0, 'hd95': 0.0}
                  for config in ('fp32', 'int8_all')]).to_csv(out/'per_image.csv', index=False)
    pd.DataFrame([{'config': config, 'latency_total_ms': latency, 'dice_mean': 1.0, 'hd95_mean': 0.0}
                  for config, latency in [('fp32', 2.0), ('int8_all', 1.0)]]).to_csv(out/'summary.csv', index=False)
    paths = figures.make_all_figures(str(out), str(data),
        {'fp32': ('FP32',), 'int8_all': ('INT8',)}, focus_configs=('int8_all',), k=1)
    assert paths and all(Path(p).is_file() and Path(p).stat().st_size > 0 for p in paths)
    # Reading a saved prediction must not modify the inference artifacts.
    assert list(np.load(out/'predictions.npz')['names']) == [case_id]
