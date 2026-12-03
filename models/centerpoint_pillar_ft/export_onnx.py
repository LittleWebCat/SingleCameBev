"""Export the model to ONNX (two graphs) and check the ONNX files against PyTorch.

    python3 export_onnx.py                  # writes onnx/pfn.onnx and onnx/rpn.onnx, then checks them
    python3 export_onnx.py --check-only     # only the check (needs onnxruntime)

pfn.onnx  pillar encoder   voxels [P, 20, 5] float32, num_points [P] int32, coors [P, 4] int32 (batch, z, y, x)
                           -> pillar_features [P, 64] float32            (P dynamic, 1 .. 200000)
rpn.onnx  2D network       bev [1, 64, 768, 768] float32
                           -> heatmap [1, 10, 192, 192] (sigmoid), reg [1, 12, ..], height [1, 6, ..],
                              dim [1, 18, ..] (log of size, exp in decode), rot [1, 12, ..] (sin, cos), vel [1, 12, ..]
The scatter of pillar features into the BEV image sits between the two (centerpoint_pillar.scatter), so the
graphs need no ScatterND and the pillar encoder can stay FP32 while the 2D network runs in FP16.
"""
import argparse
import copy
import os
import time

import numpy as np
import torch

import centerpoint_pillar as CP

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_NAMES = ["heatmap", "reg", "height", "dim", "rot", "vel"]


class _PFN(torch.nn.Module):
    """Pillar encoder with its BatchNorm folded into the linear layer (MatMul + Add only in the graph)."""

    def __init__(self, net):
        super().__init__()
        self.enc = net.pts_voxel_encoder
        layer = self.enc.pfn_layers[0]
        bn = layer.norm
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        fused = torch.nn.Linear(10, 64, bias=True)
        fused.weight.data = layer.linear.weight.data * scale[:, None]
        fused.bias.data = bn.bias.data - bn.running_mean.data * scale
        layer.linear, layer.norm = fused, torch.nn.Identity()
        layer.norm.forward = lambda x: x

    def forward(self, voxels, num_points, coors):
        return self.enc(voxels, num_points, coors)


def export(net, sample, out_dir, opset):
    v, n, c = sample
    kw = dict(opset_version=opset, do_constant_folding=True)
    try:  # TorchScript-based exporter (torch < 2.9 default; deprecated later but still the most predictable)
        torch.onnx.export(_PFN(net), (v, n, c), os.path.join(out_dir, "pfn.onnx"),
                          input_names=["voxels", "num_points", "coors"], output_names=["pillar_features"],
                          dynamic_axes={"voxels": {0: "P"}, "num_points": {0: "P"}, "coors": {0: "P"},
                                        "pillar_features": {0: "P"}}, dynamo=False, **kw)
        bev = CP.scatter(net.pts_voxel_encoder(v, n, c), c)
        torch.onnx.export(net.rpn, (bev,), os.path.join(out_dir, "rpn.onnx"), input_names=["bev"],
                          output_names=OUT_NAMES, dynamo=False, **kw)
    except TypeError:  # torch < 2.5 has no `dynamo` argument
        torch.onnx.export(_PFN(net), (v, n, c), os.path.join(out_dir, "pfn.onnx"),
                          input_names=["voxels", "num_points", "coors"], output_names=["pillar_features"],
                          dynamic_axes={"voxels": {0: "P"}, "num_points": {0: "P"}, "coors": {0: "P"},
                                        "pillar_features": {0: "P"}}, **kw)
        bev = CP.scatter(net.pts_voxel_encoder(v, n, c), c)
        torch.onnx.export(net.rpn, (bev,), os.path.join(out_dir, "rpn.onnx"), input_names=["bev"],
                          output_names=OUT_NAMES, **kw)
    import onnx
    for f in ("pfn.onnx", "rpn.onnx"):
        m = onnx.load(os.path.join(out_dir, f))
        onnx.checker.check_model(m)
        ops = sorted({nd.op_type for nd in m.graph.node})
        print(f"wrote onnx/{f} ({os.path.getsize(os.path.join(out_dir, f)) / 1e6:.1f} MB, opset {opset}): {', '.join(ops)}")


def load_clip(path):
    z = np.load(path)
    off = np.concatenate([[0], np.cumsum(z["counts"])])
    scans = [dict(xyz=z["xyz"][a:b], intensity=z["intensity"][a:b], z_norm=z["z_norm"][a:b])
             for a, b in zip(off[:-1], off[1:])]
    frames = list(z["frames"])
    targets = [frames.index(t) for t in z["targets"]]
    return scans, z["poses"], z["stamps_ns"], targets, frames, float(z["z_shift"]), int(z["sweeps"])


def check(net, out_dir, clip, n_scans):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    pfn = ort.InferenceSession(os.path.join(out_dir, "pfn.onnx"), so, providers=["CPUExecutionProvider"])
    rpn = ort.InferenceSession(os.path.join(out_dir, "rpn.onnx"), so, providers=["CPUExecutionProvider"])
    scans, poses, stamps, targets, frames, z_shift, sweeps = load_clip(clip)
    vox = CP.Voxelizer()
    worst, n_ref, n_ok = 0.0, 0, 0
    for k in targets[:n_scans]:
        pts = torch.from_numpy(CP.build_input(scans, poses, stamps, k, z_shift, sweeps))
        v, n, c = vox(pts)
        with torch.no_grad():
            ref = net(v, n, c)
        t0 = time.time()
        f = pfn.run(None, {"voxels": v.numpy(), "num_points": n.numpy(), "coors": c.numpy()})[0]
        bev = CP.scatter(torch.from_numpy(f), c)
        outs = [torch.from_numpy(o) for o in rpn.run(None, {"bev": bev.numpy()})]
        t1 = time.time()
        rel = float((outs[0] - ref[0]).abs().max())  # heatmap = class scores
        worst = max(worst, rel)
        dr = CP.to_sensor_frame(*CP.decode(ref), z_shift)
        do = CP.to_sensor_frame(*CP.decode(outs), z_shift)
        same = sum(any(o["label"] == r["label"] and abs(o["score"] - r["score"]) < 2e-4
                       and np.abs(np.subtract(o["center"], r["center"])).max() < 0.01 for o in do) for r in dr)
        n_ref, n_ok = n_ref + len(dr), n_ok + same
        print(f"scan {frames[k]}: {len(v)} pillars, onnxruntime {(t1 - t0) * 1e3:.0f} ms (CPU), "
              f"max score-map diff {rel:.1e}, boxes {same}/{len(dr)} identical", flush=True)
    print(f"ONNX vs PyTorch: {n_ok}/{n_ref} boxes identical, max score-map diff {worst:.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(HERE, "weights", "centerpoint_pillar_ft_wise05.pth"))
    ap.add_argument("--out", default=os.path.join(HERE, "onnx"))
    ap.add_argument("--clip", default=os.path.join(HERE, "samples", "clip.npz"))
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--check-scans", type=int, default=3)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    net = CP.CenterPointPillar().load(a.weights)
    if not a.check_only:
        scans, poses, stamps, targets, _, z_shift, sweeps = load_clip(a.clip)
        pts = torch.from_numpy(CP.build_input(scans, poses, stamps, targets[0], z_shift, sweeps))
        with torch.no_grad():  # the TorchScript exporter folds BatchNorm into the conv weights in place: use a copy
            export(copy.deepcopy(net), CP.Voxelizer()(pts), a.out, a.opset)
    if a.check_scans:
        check(net, a.out, a.clip, a.check_scans)


if __name__ == "__main__":
    main()
