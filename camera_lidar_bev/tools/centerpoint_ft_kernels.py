"""Triton kernels for tools/centerpoint_ft_detector.py: the input points and the pillars of CenterPoint-FT in two
fused passes instead of ~40 PyTorch operations (bit-identical to CP.build_input_torch + CP.Voxelizer; that pair, with
voxelize_fast, is the fallback when Triton is missing), and the pillar encoder with the BEV scatter in a third
(pfn_scatter; FP32 math, the canvas FP16 channel-last for the 2D network's HWC8 input). Compiled on first use and
cached on disk (~/.triton).

prepare: per sweep (newest first), its points -> the newest sweep's frame (the same relative transform as
CP.build_input) -> nuScenes-axes point (x, y, z + z_shift, intensity, time lag) written to its row, and its pillar key
(y index * GRID + x index; GRID * GRID when outside the range or grid, so such points sort last).
fill: after a stable sort by key, every sorted point that is among the first MAX_POINTS of its pillar (pillars numbered
by first appearance, at most MAX_PILLARS) is copied into its voxel slot.
"""
import numpy as np
import torch
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit
def _prepare(xyz_ptr, zn_ptr, it_ptr, n, out_ptr, key_ptr, base,
             r00, r01, r02, r10, r11, r12, r20, r21, r22, t0, t1, t2,
             lag, z_shift, half, z0, z1, voxel_xy, voxel_z,
             GRID: tl.constexpr, GROUND: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    sx = tl.load(xyz_ptr + i * 3, mask=m, other=0.0)
    sy = tl.load(xyz_ptr + i * 3 + 1, mask=m, other=0.0)
    sz = tl.load(xyz_ptr + i * 3 + 2, mask=m, other=0.0)
    # R p + t: the newest sweep's os_sensor frame (identity for the newest), rounded as cuBLAS's p @ R.T then + t
    px = tl.fma(r02, sz, tl.fma(r01, sy, r00 * sx)) + t0
    py = tl.fma(r12, sz, tl.fma(r11, sy, r10 * sx)) + t1
    if GROUND:
        z = tl.load(zn_ptr + i, mask=m, other=0.0) + z_shift
    else:
        z = tl.fma(r22, sz, tl.fma(r21, sy, r20 * sx)) + t2 + z_shift
    x = -py  # nuScenes axes: x right, y forward
    y = px
    o = (base + i) * 5
    tl.store(out_ptr + o, x, mask=m)
    tl.store(out_ptr + o + 1, y, mask=m)
    tl.store(out_ptr + o + 2, z, mask=m)
    tl.store(out_ptr + o + 3, tl.load(it_ptr + i, mask=m, other=0.0), mask=m)
    tl.store(out_ptr + o + 4, tl.zeros_like(x) + lag, mask=m)
    # grid cell exactly as CP.Voxelizer: floor((p - min) / voxel) with IEEE division
    cx = tl.floor(tl.math.div_rn(x + half, voxel_xy)).to(tl.int32)
    cy = tl.floor(tl.math.div_rn(y + half, voxel_xy)).to(tl.int32)
    cz = tl.floor(tl.math.div_rn(z - z0, voxel_z)).to(tl.int32)
    ok = ((tl.abs(x) < half) & (tl.abs(y) < half) & (z > z0) & (z < z1)
          & (cx >= 0) & (cx < GRID) & (cy >= 0) & (cy < GRID) & (cz == 0))
    tl.store(key_ptr + base + i, tl.where(ok, cy * GRID + cx, GRID * GRID), mask=m)


@triton.jit
def _fill(sk_ptr, perm_ptr, grp_ptr, starts_ptr, rank_ptr, pts_ptr, vox_ptr, n,
          BIG: tl.constexpr, MAX_POINTS: tl.constexpr, MAX_PILLARS: tl.constexpr, BLOCK: tl.constexpr):
    s = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = s < n
    m = m & (tl.load(sk_ptr + s, mask=m, other=BIG) < BIG)
    g = tl.load(grp_ptr + s, mask=m, other=0)
    pos = s - tl.load(starts_ptr + g, mask=m, other=0)
    v = tl.load(rank_ptr + g, mask=m, other=0)
    m = m & (pos < MAX_POINTS) & (v < MAX_PILLARS)
    src = tl.load(perm_ptr + s, mask=m, other=0) * 5
    dst = (v * MAX_POINTS + pos) * 5
    for c in tl.static_range(5):
        tl.store(vox_ptr + dst + c, tl.load(pts_ptr + src + c, mask=m, other=0.0), mask=m)


@triton.jit
def _pfn_scatter(vox_ptr, num_ptr, coors_ptr, w_ptr, b_ptr, canvas_ptr, P, x_off, y_off, vx, vy,
                 GRID: tl.constexpr, MAX_POINTS: tl.constexpr, SLOTS: tl.constexpr, BP: tl.constexpr,
                 NHWC: tl.constexpr):
    # mmdet3d PillarFeatureNet + the BEV scatter in one pass, in registers: point features (x, y, z, intensity, lag,
    # offset to the pillar's point mean, offset to the pillar centre), padding slots zeroed (they still count in the
    # max: relu(bias)), Linear + BatchNorm folded into w / b, ReLU, max over the pillar's MAX_POINTS slots, written to
    # the canvas at the pillar's cell. FP32 math (no TF32). NHWC: an FP16 channel-last canvas [GRID * GRID, 64], one
    # 128-byte write per pillar (the 2D network's HWC8 input); else FP32 [64, GRID * GRID] (64 writes 2.4 MB apart:
    # ~4 ms of scattered DRAM writes on the Thor's shared LPDDR5X).
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    pm = p < P
    s = tl.arange(0, SLOTS)
    sm = pm[:, None] & (s[None, :] < MAX_POINTS)
    base = (p[:, None] * MAX_POINTS + s[None, :]) * 5
    x = tl.load(vox_ptr + base, mask=sm, other=0.0)
    y = tl.load(vox_ptr + base + 1, mask=sm, other=0.0)
    z = tl.load(vox_ptr + base + 2, mask=sm, other=0.0)
    it = tl.load(vox_ptr + base + 3, mask=sm, other=0.0)
    lag = tl.load(vox_ptr + base + 4, mask=sm, other=0.0)
    n = tl.load(num_ptr + p, mask=pm, other=1).to(tl.float32)
    mx = tl.sum(x, axis=1) / n
    my = tl.sum(y, axis=1) / n
    mz = tl.sum(z, axis=1) / n
    cxi = tl.load(coors_ptr + p * 4 + 3, mask=pm, other=0)
    cyi = tl.load(coors_ptr + p * 4 + 2, mask=pm, other=0)
    cx = cxi.to(tl.float32) * vx + x_off
    cy = cyi.to(tl.float32) * vy + y_off
    real = s[None, :].to(tl.float32) < n[:, None]
    f0 = tl.where(real, x, 0.0)
    f1 = tl.where(real, y, 0.0)
    f2 = tl.where(real, z, 0.0)
    f3 = tl.where(real, it, 0.0)
    f4 = tl.where(real, lag, 0.0)
    f5 = tl.where(real, x - mx[:, None], 0.0)
    f6 = tl.where(real, y - my[:, None], 0.0)
    f7 = tl.where(real, z - mz[:, None], 0.0)
    f8 = tl.where(real, x - cx[:, None], 0.0)
    f9 = tl.where(real, y - cy[:, None], 0.0)
    ch = tl.arange(0, 64)
    acc = tl.zeros([BP, SLOTS, 64], dtype=tl.float32) + tl.load(b_ptr + ch)[None, None, :]
    acc += f0[:, :, None] * tl.load(w_ptr + ch)[None, None, :]
    acc += f1[:, :, None] * tl.load(w_ptr + 64 + ch)[None, None, :]
    acc += f2[:, :, None] * tl.load(w_ptr + 128 + ch)[None, None, :]
    acc += f3[:, :, None] * tl.load(w_ptr + 192 + ch)[None, None, :]
    acc += f4[:, :, None] * tl.load(w_ptr + 256 + ch)[None, None, :]
    acc += f5[:, :, None] * tl.load(w_ptr + 320 + ch)[None, None, :]
    acc += f6[:, :, None] * tl.load(w_ptr + 384 + ch)[None, None, :]
    acc += f7[:, :, None] * tl.load(w_ptr + 448 + ch)[None, None, :]
    acc += f8[:, :, None] * tl.load(w_ptr + 512 + ch)[None, None, :]
    acc += f9[:, :, None] * tl.load(w_ptr + 576 + ch)[None, None, :]
    acc = tl.maximum(acc, 0.0)
    acc = tl.where((s < MAX_POINTS)[None, :, None], acc, -1.0)  # slots past MAX_POINTS do not exist (relu >= 0)
    feat = tl.max(acc, axis=1)
    cell = cyi * GRID + cxi
    if NHWC:
        tl.store(canvas_ptr + cell[:, None] * 64 + ch[None, :], feat.to(tl.float16), mask=pm[:, None])
    else:
        tl.store(canvas_ptr + ch[None, :] * (GRID * GRID) + cell[:, None], feat, mask=pm[:, None])


def fold_pfn(CP, weights_path, dev):
    """The pillar encoder's Linear + BatchNorm folded (float64, then float32): w [10, 64] (feature-major), b [64]."""
    net = CP.CenterPointPillar().load(str(weights_path))
    layer = net.pts_voxel_encoder.pfn_layers[0]
    bn = layer.norm
    scale = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
    w = (layer.linear.weight.double() * scale[:, None]).t().contiguous()
    b = bn.bias.double() - bn.running_mean.double() * scale
    return w.float().to(dev), b.float().to(dev)


def pfn_scatter(CP, voxels, num_points, coors, w, b, canvas, BP=4):
    """Pillar features straight into the canvas (zeroed by the caller): FP16 channel-last [GRID * GRID * 64] or FP32
    channel-first [64, GRID * GRID], chosen by its dtype."""
    P = len(voxels)
    if P:
        _pfn_scatter[(triton.cdiv(P, BP),)](
            voxels, num_points, coors, w, b, canvas, P, float(CP.VOXEL[0] / 2 - CP.HALF_RANGE),
            float(CP.VOXEL[1] / 2 - CP.HALF_RANGE), float(CP.VOXEL[0]), float(CP.VOXEL[1]),
            GRID=CP.GRID, MAX_POINTS=CP.MAX_POINTS, SLOTS=triton.next_power_of_2(CP.MAX_POINTS), BP=BP,
            NHWC=canvas.dtype == torch.float16)


@triton.jit
def _u32(raw, b, m):  # little-endian uint32 at any byte offset (ROS point layouts need not be 4-byte aligned)
    return (tl.load(raw + b, mask=m, other=0).to(tl.uint32) | (tl.load(raw + b + 1, mask=m, other=0).to(tl.uint32) << 8)
            | (tl.load(raw + b + 2, mask=m, other=0).to(tl.uint32) << 16)
            | (tl.load(raw + b + 3, mask=m, other=0).to(tl.uint32) << 24))


@triton.jit
def _unpack(raw, n, step, xyz_out, it_out, t_out, keep_out, ox, oy, oz, oi, ot, ex0, ex1, ey0, ey1, ez0, ez1,
            lidar_dz, IT: tl.constexpr, HAS_T: tl.constexpr, LIDAR: tl.constexpr, BLOCK: tl.constexpr):
    # One PointCloud2 point per lane, from the raw message bytes: x, y, z (float32; os_lidar -> os_sensor: x, y negated,
    # z + lidar_dz), intensity (IT: 0 none, 2 uint8, 4 uint16, 6 uint32, 7 float32; at most 255), t (uint32 ns),
    # ok = finite and not at the origin, keep = ok and outside the car's own box (as ego_and_valid on the CPU).
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    b = i.to(tl.int64) * step
    x = _u32(raw, b + ox, m).to(tl.float32, bitcast=True)
    y = _u32(raw, b + oy, m).to(tl.float32, bitcast=True)
    z = _u32(raw, b + oz, m).to(tl.float32, bitcast=True)
    if LIDAR:
        x = -x
        y = -y
        z = z + lidar_dz
    if IT == 2:
        it = tl.load(raw + b + oi, mask=m, other=0).to(tl.float32)
    elif IT == 4:
        it = (tl.load(raw + b + oi, mask=m, other=0).to(tl.uint32)
              | (tl.load(raw + b + oi + 1, mask=m, other=0).to(tl.uint32) << 8)).to(tl.float32)
    elif IT == 6:
        it = _u32(raw, b + oi, m).to(tl.float32)
    elif IT == 7:
        it = _u32(raw, b + oi, m).to(tl.float32, bitcast=True)
    else:
        it = tl.zeros_like(x)
    it = tl.minimum(it, 255.0)
    ax, ay, az = tl.abs(x), tl.abs(y), tl.abs(z)
    inf = float('inf')
    ok = (ax < inf) & (ay < inf) & (az < inf) & ((ax + ay) + az > 0.1)  # (NaN compares false)
    ego = (x > ex0) & (x < ex1) & (y > ey0) & (y < ey1) & (z > ez0) & (z < ez1)
    tl.store(xyz_out + i * 3, x, mask=m)
    tl.store(xyz_out + i * 3 + 1, y, mask=m)
    tl.store(xyz_out + i * 3 + 2, z, mask=m)
    tl.store(it_out + i, it, mask=m)
    if HAS_T:
        tl.store(t_out + i, tl.where(ok, _u32(raw, b + ot, m).to(tl.int64), 0), mask=m)
    tl.store(keep_out + i, (ok & ~ego).to(tl.int8), mask=m)


INTENSITY_TYPES = (2, 4, 6, 7)  # PointField uint8, uint16, uint32, float32


def unpack(raw, n, step, offsets, intensity_type, has_t, lidar, ego_box, lidar_dz):
    """PointCloud2 data (uint8 tensor on the GPU) -> kept points xyz [k, 3] (os_sensor), intensity [k] (0-255), in the
    message's order, and the largest time offset t (ns) of the valid points (0 without t or valid points): the same as
    cloud_arrays + ego_and_valid + the compaction on the CPU. offsets: byte offsets of x, y, z, intensity, t."""
    dev = raw.device
    xyz = torch.empty((n, 3), dtype=torch.float32, device=dev)
    it = torch.empty(n, dtype=torch.float32, device=dev)
    t = torch.zeros(n if has_t else 1, dtype=torch.int64, device=dev)
    keep = torch.empty(n, dtype=torch.int8, device=dev)
    (x0, x1), (y0, y1), (z0, z1) = ego_box
    _unpack[(triton.cdiv(n, BLOCK),)](raw, n, step, xyz, it, t, keep, *offsets, float(x0), float(x1), float(y0),
                                      float(y1), float(z0), float(z1), float(lidar_dz), IT=intensity_type,
                                      HAS_T=bool(has_t), LIDAR=bool(lidar), BLOCK=BLOCK)
    idx = torch.nonzero(keep).squeeze(1)
    return xyz[idx], it[idx], int(t.max()) if has_t else 0


def prepare(CP, scans, ground, z_shift):
    """scans newest first, each with 'xyz' [n, 3] (its os_sensor frame, contiguous), 'z_norm' [n], 'intensity' [n],
    'stamp_ns' and 'pose' (4 x 4 numpy or None = identity); ground: z from 'z_norm' (else the newest frame's z), plus
    z_shift. Returns points [N, 5] and pillar keys [N] (int32)."""
    dev = scans[0]['xyz'].device
    N = sum(len(s['xyz']) for s in scans)
    pts = torch.empty((N, 5), dtype=torch.float32, device=dev)
    key = torch.empty(N, dtype=torch.int32, device=dev)
    pose = lambda s: s['pose'] if s['pose'] is not None else np.eye(4)  # noqa: E731
    Tk_inv = np.linalg.inv(pose(scans[0]))
    base = 0
    for j, s in enumerate(scans):
        n = len(s['xyz'])
        if n:
            T = np.eye(4) if j == 0 else Tk_inv @ pose(s)  # as CP.build_input (float64, then float32)
            _prepare[(triton.cdiv(n, BLOCK),)](
                s['xyz'], s['z_norm'], s['intensity'], n, pts, key, base, *[float(v) for v in T[:3, :3].reshape(-1)],
                float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
                float((scans[0]['stamp_ns'] - s['stamp_ns']) * 1e-9), float(z_shift), float(CP.HALF_RANGE),
                float(CP.Z_RANGE[0]), float(CP.Z_RANGE[1]), float(CP.VOXEL[0]), float(CP.VOXEL[2]),
                GRID=CP.GRID, GROUND=bool(ground), BLOCK=BLOCK)
        base += n
    return pts, key


def warmup(CP, dev, pfn=None):
    """Compile the kernel variants (Triton specialises sizes and offsets that are multiples of 16, and GROUND) now
    rather than during the first scans; cached on disk (~/.triton) for later starts. pfn: (canvas, w, b) to also
    compile the fused pillar encoder for that canvas (it is zeroed afterwards)."""
    sweep = lambda n: {'xyz': torch.zeros((n, 3), device=dev), 'z_norm': torch.zeros(n, device=dev),  # noqa: E731
                       'intensity': torch.zeros(n, device=dev), 'stamp_ns': 0, 'pose': None}
    for ground in (True, False):
        for sizes in ((16, 16), (17, 16), (16, 17)):
            group(CP, *prepare(CP, [sweep(n) for n in sizes], ground, 0.0))
    if pfn is not None:
        for P in (16, 17):
            pfn_scatter(CP, torch.zeros((P, CP.MAX_POINTS, 5), device=dev), torch.ones(P, dtype=torch.int32, device=dev),
                        torch.zeros((P, 4), dtype=torch.int32, device=dev), *pfn[1:], pfn[0])
        pfn[0].zero_()
    torch.cuda.synchronize()


def group(CP, pts, key):
    """Pillars from prepare(): voxels [P, MAX_POINTS, 5], num_points [P], coors [P, 4] (0, z, y, x) and the number of
    points used (a 0-d tensor); the same as CP.Voxelizer on the in-range points."""
    dev, N = pts.device, len(pts)
    G, M, MP = CP.GRID, CP.MAX_POINTS, CP.MAX_PILLARS
    sk, perm = torch.sort(key, stable=True)  # by pillar, then input order; outside points last
    valid = sk < G * G
    new = torch.ones(N, dtype=torch.bool, device=dev)
    new[1:] = sk[1:] != sk[:-1]
    new &= valid
    starts = torch.nonzero(new).squeeze(1)
    P = len(starts)
    grp = torch.cumsum(new, 0) - 1
    first = perm[starts]
    order = torch.argsort(first)  # pillars by first appearance
    rank = torch.empty_like(order)
    rank[order] = torch.arange(P, device=dev)
    nv = min(P, MP)
    vox = torch.zeros((nv, M, 5), dtype=torch.float32, device=dev)
    _fill[(triton.cdiv(N, BLOCK),)](sk, perm, grp, starts, rank, pts, vox, N, BIG=G * G, MAX_POINTS=M, MAX_PILLARS=MP,
                                     BLOCK=BLOCK)
    used = valid.sum()
    cnt = torch.diff(starts, append=used.view(1))[order[:nv]].clamp(max=M).int()
    kc = sk[starts[order[:nv]]].long()
    coors = torch.stack([torch.zeros_like(kc), torch.zeros_like(kc), kc // G, kc % G], 1).int()
    return vox, cnt, coors, used
