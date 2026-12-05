"""Diagnose why an INT8 (Q/DQ) stage is wrong. Runs on CPU with ONNX Runtime; no TensorRT needed.

One run answers, for any stage of any model:
  1. How far is the Q/DQ graph's output from the FP32 graph's output?
  2. Where does it first diverge (tensor by tensor, in graph order)?
  3. Which quantization scales are far coarser than the tensor's real range needs
     (scale >> absmax/127), and what fraction of each tensor rounds to zero?
  4. Which tensors share one scale (Concat/Add groups) and do their ranges agree?

It only reads the cached files of a run: <work_dir>/onnx/<stage>_fp32.onnx, the Q/DQ graph, and
<work_dir>/calib/calib_<stage>.npy. Nothing is modified. The report is printed and saved.

  python scripts/diagnose_stage.py --work_dir work/gms/glas --stage mapper
"""
import argparse
import collections
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

FLOAT = onnx.TensorProto.FLOAT


def float_value_infos(model):
    m = onnx.shape_inference.infer_shapes(model)
    info = {v.name: v for v in list(m.graph.value_info)}
    return m, info


def with_outputs(model, names, info):
    have = {o.name for o in model.graph.output}
    for n in names:
        if n not in have:
            model.graph.output.append(info[n])
    return model


def float_names(model, info):
    out = []
    for node in model.graph.node:
        for o in node.output:
            if o in info and info[o].type.tensor_type.elem_type == FLOAT:
                out.append(o)
    return out


def constants(model):
    c = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    for n in model.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    c[n.output[0]] = numpy_helper.to_array(a.t)
    return c


def session(model):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", required=True, help="the run's cache folder (contains onnx/ and calib/)")
    ap.add_argument("--stage", required=True, help="stage name, e.g. mapper, etn, encoder, decoder")
    ap.add_argument("--qdq", help="Q/DQ file name (default: <stage>_int8_max_qdq.onnx)")
    ap.add_argument("--n", type=int, default=8, help="calibration inputs to run (default 8)")
    ap.add_argument("--rel_flag", type=float, default=0.15, help="relative error that counts as diverged")
    ap.add_argument("--ratio_flag", type=float, default=4.0, help="scale / (absmax/127) above this is coarse")
    ap.add_argument("--out", help="report path (default: <work_dir>/diag_<stage>.txt)")
    a = ap.parse_args()

    onnx_dir = os.path.join(a.work_dir, "onnx")
    p_fp = os.path.join(onnx_dir, f"{a.stage}_fp32.onnx")
    p_q = os.path.join(onnx_dir, a.qdq or f"{a.stage}_int8_max_qdq.onnx")
    p_cal = os.path.join(a.work_dir, "calib", f"calib_{a.stage}.npy")
    for p in (p_fp, p_q, p_cal):
        if not os.path.isfile(p):
            sys.exit(f"missing file: {p}")

    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    X = np.load(p_cal)[:a.n].astype(np.float32)
    mf, info_f = float_value_infos(onnx.load(p_fp))
    mq, info_q = float_value_infos(onnx.load(p_q))
    if len(mf.graph.input) != 1:
        sys.exit("this script handles single-input stages only")
    in_name = mf.graph.input[0].name
    final_f, final_q = mf.graph.output[0].name, mq.graph.output[0].name

    consts = constants(mq)
    prod = {o: n for n in mq.graph.node for o in n.output}
    consumers = collections.defaultdict(list)
    for n in mq.graph.node:
        for i in n.input:
            consumers[i].append(n)

    # Per-tensor scales: QuantizeLinear nodes with one scalar scale, keyed by the tensor they quantize.
    scales = {}
    for n in mq.graph.node:
        if n.op_type == "QuantizeLinear" and n.input[1] in consts and consts[n.input[1]].size == 1:
            scales[n.input[0]] = float(consts[n.input[1]].flatten()[0])

    common = [t for t in float_names(mf, info_f)
              if t in info_q and info_q[t].type.tensor_type.elem_type == FLOAT]
    common_set = set(common)
    watch = [t for t in common if t in scales]  # tensors that are quantized and comparable

    mf = with_outputs(mf, common, info_f)
    mq = with_outputs(mq, common, info_q)
    sf, sq = session(mf), session(mq)
    names_f = [o.name for o in sf.get_outputs()]
    names_q = [o.name for o in sq.get_outputs()]
    # final outputs are among the model outputs; locate them by name
    idx_ff, idx_fq = names_f.index(final_f), names_q.index(final_q)

    sum_rel = collections.defaultdict(float)
    sum_qrt = collections.defaultdict(float)
    absmax = collections.defaultdict(float)
    zeroed = collections.defaultdict(float)
    final_rel = []
    for i in range(len(X)):
        feed = {in_name: X[i:i + 1]}
        of, oq = sf.run(None, feed), sq.run(None, feed)
        df, dq = dict(zip(names_f, of)), dict(zip(names_q, oq))
        a_, b_ = df[final_f].astype(np.float64), dq[final_q].astype(np.float64)
        final_rel.append(np.linalg.norm(a_ - b_) / (np.linalg.norm(a_) + 1e-12))
        for t in common:
            x, y = df[t].astype(np.float64), dq[t].astype(np.float64)
            sum_rel[t] += np.linalg.norm(x - y) / (np.linalg.norm(x) + 1e-12)
            absmax[t] = max(absmax[t], float(np.abs(x).max()))
            if t in scales:
                # local Q/DQ round trip of the FP32 value alone (independent of upstream damage)
                rt = np.clip(np.round(x / scales[t]), -128, 127) * scales[t]
                sum_qrt[t] += np.linalg.norm(x - rt) / (np.linalg.norm(x) + 1e-12)
                zeroed[t] += float((np.abs(x) < scales[t] / 2).mean())
    n = len(X)
    rel = {t: sum_rel[t] / n for t in common}
    qrt = {t: sum_qrt[t] / n for t in scales}

    say(f"stage={a.stage}  fp32={os.path.basename(p_fp)}  qdq={os.path.basename(p_q)}  inputs={n}")
    say(f"shared float tensors compared: {len(common)}; quantized tensors with a scalar scale: {len(scales)}")
    say("")
    say(f"1. FINAL OUTPUT relative L2 error (qdq vs fp32): mean {np.mean(final_rel):.4f}  max {np.max(final_rel):.4f}")
    say("   (a few percent is normal for INT8; about 1.0 or more means the output is unrelated to FP32)")

    first = [t for t in common if rel[t] > a.rel_flag]
    say("")
    say(f"2. FIRST DIVERGENCE (relative error > {a.rel_flag}), in graph order: "
        f"{len(first)} of {len(common)} tensors exceed it")
    for t in first[:10]:
        say(f"   {rel[t]:6.3f}  {t}")
    if not first:
        say("   none: the quantized graph tracks FP32 on every shared tensor")

    say("")
    say(f"3. COARSE SCALES: scale / (absmax/127) > {a.ratio_flag}  "
        "(ideal ratio is about 1; large means most values round to zero)")
    rows = []
    for t in watch:
        ideal = max(absmax[t], 1e-12) / 127.0
        rows.append((scales[t] / ideal, t, ideal, zeroed[t] / n))
    coarse = sorted([r for r in rows if r[0] > a.ratio_flag], reverse=True)
    say(f"   {len(coarse)} of {len(rows)} quantized tensors are coarse")
    for ratio, t, ideal, zf in coarse[:15]:
        say(f"   ratio {ratio:7.1f}  scale {scales[t]:8.4f}  ideal {ideal:8.4f}  "
            f"rounds-to-zero {zf*100:5.1f}%  local round-trip err {qrt.get(t, float('nan')):.3f}  {t}")
    bad_rt = [t for t in common if qrt.get(t, 0) > a.rel_flag]
    say(f"   tensors whose FP32 value loses more than {a.rel_flag:.0%} of its signal in its own Q/DQ round trip "
        f"(local, not inherited): {len(bad_rt)}")
    for t in bad_rt[:10]:
        say(f"     {qrt[t]:6.3f}  {t}")

    say("")
    say("4. SHARED SCALES (tensors quantized with the same scale value, e.g. Concat/Add groups)")
    groups = collections.defaultdict(list)
    for t, s in scales.items():
        groups[f"{s:.6g}"].append(t)
    shown = 0
    for key, ts in sorted(groups.items(), key=lambda kv: -float(kv[0])):
        if len(ts) < 2:
            continue
        ideals = [absmax[t] / 127.0 for t in ts if t in absmax]
        if not ideals:
            continue
        spread = max(ideals) / max(min(ideals), 1e-12)
        flag = "  <-- ranges differ a lot: one scale cannot fit all" if spread > a.ratio_flag else ""
        say(f"   scale {float(key):8.4f}: {len(ts)} tensors, ideal scales {min(ideals):.4f} .. {max(ideals):.4f} "
            f"(spread {spread:.1f}x){flag}")
        if flag and shown < 6:
            for t in ts:
                ops = ",".join(sorted({c.op_type for c in consumers.get(t, []) if not c.op_type.endswith('Linear')}))
                say(f"        absmax {absmax.get(t, float('nan')):9.2f}  feeds [{ops}]  {t}")
            shown += 1

    say("")
    say("VERDICT (heuristic, read with the numbers above)")
    if np.mean(final_rel) < 0.3:
        say("   The Q/DQ graph's final output tracks FP32; the INT8 degradation is ordinary quantization error."
            + (" (Some scales are coarse, see section 3, but the output absorbs it.)" if coarse else ""))
    elif coarse:
        flagged_groups = [k for k, ts in groups.items() if len(ts) > 1 and any(t in absmax for t in ts)
                          and max(absmax.get(t, 0) for t in ts) / max(min(absmax.get(t, 1e-12) for t in ts), 1e-12) > a.ratio_flag]
        if flagged_groups:
            say("   Coarse scales are shared by tensors with very different ranges (section 4). This is the\n"
                "   scale-sharing failure of per-tensor INT8: small-range tensors are forced onto the coarse scale.")
        else:
            say("   Coarse scales on single tensors: calibration produced a scale far above the tensor's range.\n"
                "   Check the calibration data and ModelOpt version.")
    else:
        say("   The graph diverges but no scale is coarse: look at the first diverging tensor (section 2).")

    out = a.out or os.path.join(a.work_dir, f"diag_{a.stage}.txt")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nreport saved to {out}")


if __name__ == "__main__":
    main()
