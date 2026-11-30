"""Run the fine-tuned CenterPoint-PointPillars on the sample clip, check its boxes against the mmdet3d reference
and time every stage. Made for the Jetson AGX Thor; works on any CUDA GPU.

    python3 run.py --backend torch                     # plain PyTorch, FP32 (the reference implementation)
    python3 run.py --backend torch --rpn-precision fp16  # plain PyTorch, 2D network in FP16
    python3 run.py --backend trt                       # TensorRT; builds engines/ from onnx/ on first use
    python3 run.py --backend trt --rpn-precision fp32  # TensorRT with the 2D network in FP32

Prints, per stage, the median / p90 latency over --repeat passes (first pass = warm-up), and how many of the
reference boxes were found. Writes out/dets_<tag>.jsonl (boxes per scan) and out/summary_<tag>.json.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import centerpoint_pillar as CP

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_NAMES = ["heatmap", "reg", "height", "dim", "rot", "vel"]
STAGES = ["input", "voxelize", "pfn", "scatter", "rpn", "decode"]


# ---------------------------------------------------------------- TensorRT
def build_engine(onnx_path, engine_path, fp16, profile=None, workspace_gb=4):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):  # needed by TensorRT 8, ignored by 10
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if profile:
        p = builder.create_optimization_profile()
        for name, (mn, opt, mx) in profile.items():
            p.set_shape(name, mn, opt, mx)
        config.add_optimization_profile(p)
    t0 = time.time()
    ser = builder.build_serialized_network(network, config)
    if ser is None:
        raise RuntimeError(f"TensorRT could not build {engine_path}")
    os.makedirs(os.path.dirname(engine_path), exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(ser)
    print(f"built {engine_path} with TensorRT {trt.__version__} in {time.time() - t0:.0f} s", flush=True)


class TRTModule:
    """A TensorRT engine called with / returning torch CUDA tensors (TensorRT >= 8.5 tensor API)."""

    def __init__(self, engine_path):
        import tensorrt as trt
        self.trt = trt
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.dtypes = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16,
                       trt.DataType.INT32: torch.int32, trt.DataType.INT8: torch.int8, trt.DataType.BOOL: torch.bool}
        if hasattr(trt.DataType, "INT64"):
            self.dtypes[trt.DataType.INT64] = torch.int64

    def __call__(self, **inputs):
        keep = []
        for n in self.inputs:
            t = inputs[n].contiguous().to(self.dtypes[self.engine.get_tensor_dtype(n)])
            keep.append(t)
            self.ctx.set_input_shape(n, tuple(t.shape))
            self.ctx.set_tensor_address(n, t.data_ptr())
        outs = {}
        for n in self.outputs:
            o = torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=self.dtypes[self.engine.get_tensor_dtype(n)],
                            device="cuda")
            self.ctx.set_tensor_address(n, o.data_ptr())
            outs[n] = o
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return outs


# ---------------------------------------------------------------- reference check
def compare(ref, got, tol=0.1):
    """Greedy same-label match within tol m (xy). Returns matched pairs (ref, got)."""
    used, pairs = set(), []
    for r in sorted(ref, key=lambda b: -b["score"]):
        best = None
        for j, g in enumerate(got):
            if j in used or g["label"] != r["label"]:
                continue
            d = float(np.hypot(g["center"][0] - r["center"][0], g["center"][1] - r["center"][1]))
            if d < tol and (best is None or d < best[1]):
                best = (j, d)
        if best:
            used.add(best[0])
            pairs.append((r, got[best[0]]))
    return pairs


def load_clip(path, device):
    z = np.load(path)
    off = np.concatenate([[0], np.cumsum(z["counts"])])
    scans = []
    for a, b in zip(off[:-1], off[1:]):
        scans.append({k: torch.from_numpy(np.ascontiguousarray(z[k][a:b])).to(device)
                      for k in ("xyz", "intensity", "z_norm")})
    frames = [int(f) for f in z["frames"]]
    targets = [frames.index(int(t)) for t in z["targets"]]
    return scans, z["poses"], z["stamps_ns"], targets, frames, float(z["z_shift"]), int(z["sweeps"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["torch", "trt"], default="trt")
    ap.add_argument("--rpn-precision", choices=["fp16", "fp32"], default=None,
                    help="2D network precision (default: fp16 for trt, fp32 for torch)")
    ap.add_argument("--pfn-precision", choices=["fp16", "fp32"], default="fp32", help="TensorRT pillar encoder")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the TensorRT engines even if they exist")
    ap.add_argument("--repeat", type=int, default=5, help="passes over the clip; the first one is warm-up")
    ap.add_argument("--device", default="cuda", help="cuda, or cpu for the torch backend")
    ap.add_argument("--clip", default=os.path.join(HERE, "samples", "clip.npz"))
    ap.add_argument("--reference", default=os.path.join(HERE, "samples", "reference_mmdet3d.jsonl"))
    ap.add_argument("--weights", default=os.path.join(HERE, "weights", "centerpoint_pillar_ft_wise05.pth"))
    ap.add_argument("--no-ground-normalize", action="store_true",
                    help="feed the sensor z instead of the map-normalised z (what a car without the map would see; "
                         "boxes then differ from the reference)")
    ap.add_argument("--thr", type=float, default=0.5, help="score threshold for the 'confident boxes' check")
    a = ap.parse_args()
    dev = torch.device(a.device)
    cuda = dev.type == "cuda"
    if a.backend == "trt" and not cuda:
        raise SystemExit("the TensorRT backend needs --device cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    a.rpn_precision = a.rpn_precision or ("fp16" if a.backend == "trt" else "fp32")
    tag = f"torch_rpn-{a.rpn_precision}" if a.backend == "torch" else f"trt_pfn-{a.pfn_precision}_rpn-{a.rpn_precision}"
    if a.no_ground_normalize:
        tag += "_rawz"
    gpu = torch.cuda.get_device_name(0) if cuda else "cpu"
    print(f"torch {torch.__version__}, device {gpu}, backend {tag}", flush=True)

    vox = CP.Voxelizer()
    if a.backend == "torch":
        net = CP.CenterPointPillar().load(a.weights).to(dev)
        pfn = lambda v, n, c: net.pts_voxel_encoder(v, n, c)  # noqa: E731
        if a.rpn_precision == "fp16":
            net.rpn.half()
            rpn = lambda bev: net.rpn(bev.half())  # noqa: E731
        else:
            rpn = lambda bev: net.rpn(bev)  # noqa: E731
    else:
        import tensorrt as trt
        print(f"TensorRT {trt.__version__}", flush=True)
        eng = os.path.join(HERE, "engines")
        pfn_e = os.path.join(eng, f"pfn_{a.pfn_precision}.engine")
        rpn_e = os.path.join(eng, f"rpn_{a.rpn_precision}.engine")
        P = CP.MAX_PILLARS
        if a.rebuild or not os.path.exists(pfn_e):
            build_engine(os.path.join(HERE, "onnx", "pfn.onnx"), pfn_e, a.pfn_precision == "fp16", profile={
                "voxels": ((1, 20, 5), (70000, 20, 5), (P, 20, 5)), "num_points": ((1,), (70000,), (P,)),
                "coors": ((1, 4), (70000, 4), (P, 4))})
        if a.rebuild or not os.path.exists(rpn_e):
            build_engine(os.path.join(HERE, "onnx", "rpn.onnx"), rpn_e, a.rpn_precision == "fp16")
        pfn_m, rpn_m = TRTModule(pfn_e), TRTModule(rpn_e)
        pfn = lambda v, n, c: pfn_m(voxels=v, num_points=n, coors=c)["pillar_features"]  # noqa: E731
        rpn = lambda bev: tuple(rpn_m(bev=bev)[k] for k in OUT_NAMES)  # noqa: E731

    scans, poses, stamps, targets, frames, z_shift, sweeps = load_clip(a.clip, dev)
    ref = {r["frame"]: r["dets"] for r in map(json.loads, open(a.reference))}
    times = {s: [] for s in STAGES}
    results = {}
    with torch.no_grad():
        for rep in range(a.repeat):
            for k in targets:
                t = [time.perf_counter()]
                pts = CP.build_input_torch(scans, poses, stamps, k, z_shift, sweeps, not a.no_ground_normalize)
                sync(); t.append(time.perf_counter())
                v, n, c = vox(pts)
                sync(); t.append(time.perf_counter())
                f = pfn(v, n, c)
                sync(); t.append(time.perf_counter())
                bev = CP.scatter(f.float(), c)
                sync(); t.append(time.perf_counter())
                outs = rpn(bev)
                sync(); t.append(time.perf_counter())
                boxes, scores, labels = CP.decode(outs)
                sync(); t.append(time.perf_counter())
                if rep > 0 or a.repeat == 1:
                    for i, s in enumerate(STAGES):
                        times[s].append((t[i + 1] - t[i]) * 1e3)
                if rep == 0:
                    results[frames[k]] = dict(n_points=len(pts), n_pillars=len(v),
                                              dets=CP.to_sensor_frame(boxes, scores, labels, z_shift))
            print(f"pass {rep + 1}/{a.repeat} done", flush=True)

    # timing
    tot = np.sum([times[s] for s in STAGES], axis=0)
    lines = [f"{'stage':10s} {'median ms':>10s} {'p90 ms':>8s}"]
    for s in STAGES:
        lines.append(f"{s:10s} {np.median(times[s]):10.1f} {np.percentile(times[s], 90):8.1f}")
    lines.append(f"{'total':10s} {np.median(tot):10.1f} {np.percentile(tot, 90):8.1f}")
    print("\n" + "\n".join(lines))

    # check against the mmdet3d reference
    n_ref = n_hit = n_ref_hi = n_hit_hi = n_new_hi = 0
    ds, dc = [], []
    for fr, r in results.items():
        R, G = ref.get(fr, []), r["dets"]
        pairs = compare(R, G)
        n_ref, n_hit = n_ref + len(R), n_hit + len(pairs)
        ds += [abs(g["score"] - x["score"]) for x, g in pairs]
        dc += [float(np.hypot(g["center"][0] - x["center"][0], g["center"][1] - x["center"][1])) for x, g in pairs]
        Rh, Gh = [b for b in R if b["score"] >= a.thr], [b for b in G if b["score"] >= a.thr]
        ph = compare(Rh, Gh, tol=0.3)
        n_ref_hi, n_hit_hi, n_new_hi = n_ref_hi + len(Rh), n_hit_hi + len(ph), n_new_hi + len(Gh) - len(ph)
    check = dict(ref_boxes=n_ref, found=n_hit, ref_boxes_confident=n_ref_hi, found_confident=n_hit_hi,
                 new_confident=n_new_hi, score_diff_median=float(np.median(ds)) if ds else None,
                 score_diff_max=float(np.max(ds)) if ds else None, centre_diff_max_m=float(np.max(dc)) if dc else None)
    print(f"\nreference check over {len(results)} scans:")
    print(f"  all boxes (score >= 0.1): {n_hit}/{n_ref} found (same class, centre within 10 cm)")
    print(f"  confident boxes (score >= {a.thr}): {n_hit_hi}/{n_ref_hi} found, {n_new_hi} not in the reference")
    if ds:
        print(f"  score difference: median {np.median(ds):.4f}, max {np.max(ds):.4f};"
              f" centre difference max {np.max(dc) * 100:.1f} cm")

    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    with open(os.path.join(HERE, "out", f"dets_{tag}.jsonl"), "w") as f:
        for fr, r in results.items():
            f.write(json.dumps(dict(frame=fr, **r)) + "\n")
    summary = dict(backend=tag, device=gpu, torch=torch.__version__, scans=len(results), passes=a.repeat,
                   latency_ms={s: dict(median=float(np.median(times[s])), p90=float(np.percentile(times[s], 90)))
                               for s in STAGES},
                   total_ms=dict(median=float(np.median(tot)), p90=float(np.percentile(tot, 90))), check=check)
    if a.backend == "trt":
        import tensorrt as trt
        summary["tensorrt"] = trt.__version__
    json.dump(summary, open(os.path.join(HERE, "out", f"summary_{tag}.json"), "w"), indent=1)
    print(f"\nwrote out/dets_{tag}.jsonl and out/summary_{tag}.json")


if __name__ == "__main__":
    main()
