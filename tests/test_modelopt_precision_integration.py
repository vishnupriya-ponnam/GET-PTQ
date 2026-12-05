"""Optional CPU ModelOpt integration; full quantization/TRT still needs cluster smoke."""
import numpy as np
import onnx
import pytest
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from get_ptq.quantize import verify_fp32_exceptions

def graph(qdq):
 table=nh.from_array((np.arange(32,dtype=np.float32).reshape(8,4)/17),'decoder.lut.weight')
 weights=nh.from_array(np.full((2,4,1,1),.25,dtype=np.float32),'conv.weight')
 nodes=[h.make_node('Gather',['decoder.lut.weight','tokens'],['emb'],name='/decoder/lut/Gather',axis=0),h.make_node('Transpose',['emb'],['features'],name='permute',perm=[0,3,1,2])]
 inits=[table,weights]
 inp='features'
 if qdq:
  inits += [nh.from_array(np.array(.125,dtype=np.float32),'scale'),nh.from_array(np.array(0,dtype=np.int8),'zp')]
  nodes += [h.make_node('QuantizeLinear',['features','scale','zp'],['quant'],name='features_Q'),h.make_node('DequantizeLinear',['quant','scale','zp'],['dequant'],name='features_DQ')]
  inp='dequant'
 nodes += [h.make_node('Conv',[inp,'conv.weight'],['out'],name='conv',kernel_shape=[1,1])]
 m=h.make_model(h.make_graph(nodes,'decoder',[h.make_tensor_value_info('tokens',T.INT32,[1,2,2])],[h.make_tensor_value_info('out',T.FLOAT,[1,2,2,2])],inits),opset_imports=[h.make_opsetid('',19)])
 m.ir_version=10
 return m


@pytest.mark.parametrize("qdq", [False, True])
@pytest.mark.parametrize("protected", [False, True])
def test_actual_modelopt_runtime_precision_preserves_gss_lut(tmp_path, qdq, protected):
    precision = pytest.importorskip("modelopt.onnx.quantization.precision_utils")
    original = graph(qdq)
    converted = precision._convert_to_runtime_precision(
        original,
        quantize_mode="int8",
        high_precision_dtype="fp16",
        op_types_to_exclude_fp16=["Gather"] if protected else [],
    )
    onnx.checker.check_model(converted)
    path = tmp_path / "converted.onnx"
    onnx.save(converted, path)
    lut = next(i for i in converted.graph.initializer if i.name == "decoder.lut.weight")
    exceptions = ("/decoder/lut/Gather", "decoder.lut.weight")
    if protected:
        assert lut.data_type == T.FLOAT
        np.testing.assert_array_equal(nh.to_array(lut), np.arange(32, dtype=np.float32).reshape(8, 4) / 17)
        verify_fp32_exceptions(str(path), exceptions)
        gather = next(n for n in converted.graph.node if n.name == exceptions[0])
        assert gather.input[0] == "decoder.lut.weight"
        # Exact FP32 lookup, then FP16 downstream processing: this is the intended mixed recipe.
        assert any(n.op_type == "Cast" and "emb" in n.input
                   and any(a.name == "to" and a.i == T.FLOAT16 for a in n.attribute)
                   for n in converted.graph.node)
    else:
        assert lut.data_type == T.FLOAT16
        with pytest.raises(RuntimeError, match="was lowered"):
            verify_fp32_exceptions(str(path), exceptions)
