import numpy as np
import pytest

from get_ptq.metrics import all_metrics


def test_binary_inputs_ok():
    m = all_metrics(np.eye(8, dtype=np.uint8), np.eye(8, dtype=np.uint8))
    assert m["dice"] == 1.0


@pytest.mark.parametrize("which", ["pred", "gt"])
def test_ignore_label_255_is_rejected(which):
    a = np.zeros((8, 8), np.uint8)
    b = a.copy(); b[0, 0] = 255
    with pytest.raises(ValueError, match="outside"):
        all_metrics(b if which == "pred" else a, a if which == "pred" else b)
