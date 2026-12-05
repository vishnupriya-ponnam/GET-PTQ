"""The concat_aware INT8 variant: the graph rule, build-identity handling, and that the default is unchanged."""
import json

import onnx
import pytest
import torch

from get_ptq.quantize import INT8_VARIANTS, concat_consumer_nodes


class _Skip(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Conv2d(4, 8, 3, padding=1)
        self.b = torch.nn.Conv2d(8, 8, 3, padding=1)
        self.o = torch.nn.Conv2d(16, 4, 1)   # the only reader of the Concat output

    def forward(self, x):
        a = self.a(x)
        return self.o(torch.cat([a, self.b(a)], 1))


@pytest.fixture()
def onnx_path(tmp_path):
    p = str(tmp_path / "m.onnx")
    torch.onnx.export(_Skip().eval(), torch.randn(1, 4, 8, 8), p, input_names=["x"], output_names=["y"], dynamo=False)
    return p


def test_variants_listed():
    assert INT8_VARIANTS == ("none", "concat_aware")


def test_rule_selects_only_concat_readers(onnx_path):
    nodes = concat_consumer_nodes(onnx_path)
    assert len(nodes) == 1
    m = onnx.load(onnx_path)
    cat_out = [n.output[0] for n in m.graph.node if n.op_type == "Concat"][0]
    reader = [n for n in m.graph.node if n.name == nodes[0]][0]
    assert cat_out in reader.input and reader.op_type == "Conv"


def test_graph_without_concat_selects_nothing(tmp_path):
    p = str(tmp_path / "plain.onnx")
    torch.onnx.export(torch.nn.Conv2d(2, 2, 1).eval(), torch.randn(1, 2, 4, 4), p, dynamo=False)
    assert concat_consumer_nodes(p) == []


def test_default_identity_is_unchanged_and_variant_changes_it():
    from get_ptq.manifest import build_identity

    class A:
        stages = []
        def identity(self):
            return {"model": "x"}

    base = build_identity(A(), ["a"], "max", 0, 17, 1, {})
    assert build_identity(A(), ["a"], "max", 0, 17, 1, {}, int8_variant="none") == base
    var = build_identity(A(), ["a"], "max", 0, 17, 1, {}, int8_variant="concat_aware")
    assert var != base and var["calibration"]["int8_variant"] == "concat_aware"
    assert "int8_variant" not in base["calibration"]   # old caches without the key still validate


def test_gms_mapper_has_concat_consumers_if_available():
    import os
    gms = os.environ.get("GMS_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "GMS"))
    if not os.path.isdir(os.path.join(gms, "networks")):
        pytest.skip("GMS checkout not found")
    import importlib.util, tempfile
    from get_ptq.models.gms import _load_module
    import yaml
    mod = _load_module("gms_src.latent_mapping_model_v", os.path.join(gms, "networks", "latent_mapping_model.py"))
    cfg = yaml.safe_load(open(os.path.join(gms, "configs", "busi_valid.yaml")))
    net = mod.ResAttnUNet_DS(in_channel=cfg["in_channel"], out_channels=cfg["out_channels"],
                             num_res_blocks=cfg["num_res_blocks"], ch=cfg["ch"], ch_mult=tuple(cfg["ch_mult"])).eval()
    from get_ptq.models.gms import MapperPart
    p = os.path.join(tempfile.mkdtemp(), "mapper.onnx")
    torch.onnx.export(MapperPart(net), torch.randn(1, 4, 28, 28), p, input_names=["mu"], output_names=["out"], dynamo=False)
    nodes = concat_consumer_nodes(p)
    assert len(nodes) >= 3 and all(isinstance(n, str) and n for n in nodes)
