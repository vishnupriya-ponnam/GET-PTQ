"""Tensor contracts, recipe validation and stage-chain wiring (CPU only, no TensorRT)."""
import pytest
import torch

from get_ptq.models.base import (ModelAdapter, Stage, TensorSpec, run_stage_chain, three_stage_recipes,
                                 validate_recipes)


class Toy(ModelAdapter):
    name = "toy"

    def __init__(self):
        a = TensorSpec("image", (1, 3, 4, 4))
        tok = TensorSpec("tokens", (1, 2, 2), "int32", (0, 7))
        out = TensorSpec("score", (1, 1, 4, 4))
        head = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 2, 2), torch.nn.Flatten(2))

        class Head(torch.nn.Module):          # multi-output stage: argmax tokens + a second float output
            def forward(s, x):
                f = head(x)                   # (1, 8, 4)
                return f.argmax(1).view(1, 2, 2).to(torch.int32), f

        class Dec(torch.nn.Module):
            def forward(s, t, f):
                return torch.ones(1, 1, 4, 4) * t.float().mean() + f.mean()

        feat = TensorSpec("feat", (1, 8, 4))
        self.stages = [Stage("head", Head(), [a], [tok, feat]), Stage("dec", Dec(), [tok, feat], [out])]
        self.recipes = three_stage_recipes()


def test_integer_dummy_is_in_range_and_integer():
    s = TensorSpec("tokens", (1, 56, 56), "int32", (0, 8191))
    d = s.dummy()
    assert d.dtype == torch.int32 and int(d.min()) >= 0 and int(d.max()) <= 8191
    with pytest.raises(ValueError):
        TensorSpec("t", (1,), "int32").dummy()           # integer tensor without a valid range


def test_check_rejects_bad_shape_dtype_and_range():
    s = TensorSpec("tokens", (1, 2, 2), "int32", (0, 7))
    s.check(torch.zeros(1, 2, 2, dtype=torch.int32))
    for bad in (torch.zeros(1, 2, 3, dtype=torch.int32), torch.zeros(1, 2, 2),
                torch.full((1, 2, 2), 9, dtype=torch.int32)):
        with pytest.raises(ValueError):
            s.check(bad)


def test_chain_wires_named_multi_tensor_stages():
    m = Toy()
    pool = run_stage_chain(m.stages, {"image": torch.randn(1, 3, 4, 4)})
    assert pool["tokens"].dtype == torch.int32 and "feat" in pool and pool["score"].shape == (1, 1, 4, 4)


def test_recipe_validation():
    m = Toy()
    m.recipes = {"fp32": ("FP32", "fp32", "fp32")}
    validate_recipes(m, {"fp32": ("FP32", "fp32", "fp32")})
    with pytest.raises(ValueError, match="unknown"):
        validate_recipes(m, {"int8_all": ("x", "int8", "int8")})
    with pytest.raises(ValueError, match="differs"):
        validate_recipes(m, {"fp32": ("FP32", "fp16", "fp16")})
    m.recipes = three_stage_recipes()
    with pytest.raises(ValueError, match="stages"):      # a 3-stage recipe is never silently zipped onto 2 stages
        validate_recipes(m, {"fp32": m.recipes["fp32"]})


def test_nine_get_recipes_unchanged():
    r = three_stage_recipes()
    assert list(r) == ["fp32", "fp16", "int8_all", "int8_enc", "int8_etn", "int8_dec",
                       "mix_vae8_etn16", "mix_enc8_fp16", "mix_int8_fp16"]
    assert r["mix_vae8_etn16"][1:] == ("int8", "fp16", "int8")
    assert r["mix_int8_fp16"][1:] == ("int8_fp16",) * 3


def test_stage_chain_rejects_out_of_range_tokens_and_nonfinite_intermediates():
    m = Toy()
    # 1) Out-of-range integer token emitted by stage 0 must fail before decoder Gather runs
    def bad_tok_runner(st, ins):
        if st.name == "head":
            return torch.full((1, 2, 2), 99, dtype=torch.int32), torch.zeros(1, 8, 4)
        return st(*ins)

    with pytest.raises(ValueError, match="outside"):
        run_stage_chain(m.stages, {"image": torch.randn(1, 3, 4, 4)}, runner=bad_tok_runner)

    # 2) Non-finite intermediate float emitted by stage 0 must fail when check_finite=True (eval_policy='v2')
    def nan_feat_runner(st, ins):
        if st.name == "head":
            return torch.zeros(1, 2, 2, dtype=torch.int32), torch.full((1, 8, 4), float("nan"))
        return st(*ins)

    with pytest.raises(ValueError, match="non-finite"):
        run_stage_chain(m.stages, {"image": torch.randn(1, 3, 4, 4)}, runner=nan_feat_runner, check_finite=True)

    # 3) Wrong output count must fail loudly instead of silent zip truncation
    def short_runner(st, ins):
        return (torch.zeros(1, 2, 2, dtype=torch.int32),)

    with pytest.raises(ValueError, match="output"):
        run_stage_chain(m.stages, {"image": torch.randn(1, 3, 4, 4)}, runner=short_runner)
