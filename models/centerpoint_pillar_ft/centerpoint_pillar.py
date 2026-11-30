"""CenterPoint-PointPillars, fine-tuned on the Ouster OS1-128 drive, in plain PyTorch (no mmcv / mmdet3d).

A line-by-line re-implementation of the mmdet3d 0.17.1 model the weights were trained with
(`centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus`, BEV range widened to +-76.8 m),
so the checkpoint loads unchanged and the boxes are the same. Needs only torch (>= 1.9) and numpy.

Pipeline (see README.md):
    raw scans + poses --build_input()--> points [N, 5] (nuScenes axes: x right, y forward, z up,
        intensity, time lag)
    --Voxelizer--> pillars: voxels [P, 20, 5], num_points [P], coors [P, 4] (batch, z, y, x)
    --PillarEncoder (pfn.onnx)--> pillar features [P, 64]
    --scatter()--> BEV image [1, 64, 768, 768]
    --RPN (rpn.onnx: SECOND backbone + SECONDFPN neck + CenterHead)--> 6 head maps at 192 x 192
    --decode()--> boxes, circle NMS per task --to_sensor_frame()--> list of dicts (sensor frame)
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle",
           "pedestrian", "traffic_cone"]
TASKS = [["car"], ["truck", "construction_vehicle"], ["bus", "trailer"], ["barrier"], ["motorcycle", "bicycle"],
         ["pedestrian", "traffic_cone"]]
HALF_RANGE = 76.8                 # BEV covers x, y in [-76.8, 76.8) m around the sensor
Z_RANGE = (-5.0, 3.0)             # metres, nuScenes-style z (road at about -1.84)
VOXEL = (0.2, 0.2, 8.0)           # one pillar = 0.2 x 0.2 m, full height
GRID = int(round(2 * HALF_RANGE / VOXEL[0]))   # 768 x 768 pillars
MAX_POINTS = 20                   # points kept per pillar (first 20 in input order)
MAX_PILLARS = 200000              # pillars kept per scan (in order of first point)
OUT_STRIDE = 4                    # head maps are GRID / 4 = 192 x 192
MAX_NUM = 500                     # top-k candidates per task
SCORE_THR = 0.1                   # decoder keeps scores > 0.1
POST_CENTER_RANGE = (-HALF_RANGE - 10, -HALF_RANGE - 10, -10.0, HALF_RANGE + 10, HALF_RANGE + 10, 10.0)
CIRCLE_NMS = [4, 12, 10, 1, 0.85, 0.175]       # per task; squared centre distance (m^2) as in mmdet3d
POST_MAX = 83                     # boxes kept per task after NMS
NUS_LIDAR_HEIGHT = 1.84           # nuScenes LIDAR_TOP height above the road


# ---------------------------------------------------------------- input: sweeps -> points
def build_input(scans, poses, stamps_ns, k, z_shift, sweeps=10, ground_normalize=True):
    """nuScenes-style input for scan k from the scans k, k-1, ..., k-sweeps+1.

    scans: list of dicts with "xyz" [n, 3] (sensor frame: x forward, y left, z up, ego-car returns
        removed), "intensity" [n] and, for ground normalisation, "z_norm" [n] (height above the local
        road + the ego road height, i.e. the z the point would have on a flat road).
    poses: [N, 4, 4] sensor-to-world, stamps_ns: [N] scan times. Older sweeps are moved into scan k's
        frame with the poses (motion compensation); their time lag (s) is the 5th channel.
    """
    Tk_inv = np.linalg.inv(poses[k])
    chunks = []
    for j in range(k, max(-1, k - sweeps), -1):
        s = scans[j]
        p = s["xyz"]
        if j != k:
            T = Tk_inv @ poses[j]
            p = p @ T[:3, :3].T + T[:3, 3]
        z = s["z_norm"] if ground_normalize else p[:, 2]
        lag = np.full(len(p), (stamps_ns[k] - stamps_ns[j]) * 1e-9, np.float32)
        chunks.append(np.column_stack([-p[:, 1], p[:, 0], z + z_shift, s["intensity"], lag]).astype(np.float32))
    pts = np.concatenate(chunks)
    m = ((np.abs(pts[:, 0]) < HALF_RANGE) & (np.abs(pts[:, 1]) < HALF_RANGE)
         & (pts[:, 2] > Z_RANGE[0]) & (pts[:, 2] < Z_RANGE[1]))
    return pts[m]


def build_input_torch(scans, poses, stamps_ns, k, z_shift, sweeps=10, ground_normalize=True):
    """build_input() on the GPU: scans hold torch tensors ("xyz" [n, 3], "intensity" [n], "z_norm" [n]) already
    on the device; poses / stamps_ns stay numpy. Same points in the same order (float rounding aside)."""
    dev = scans[k]["xyz"].device
    Tk_inv = np.linalg.inv(poses[k])
    chunks = []
    for j in range(k, max(-1, k - sweeps), -1):
        s = scans[j]
        p = s["xyz"]
        if j != k:
            T = torch.as_tensor(Tk_inv @ poses[j], dtype=torch.float32, device=dev)
            p = p @ T[:3, :3].t() + T[:3, 3]
        z = s["z_norm"] if ground_normalize else p[:, 2]
        lag = torch.full_like(z, float((stamps_ns[k] - stamps_ns[j]) * 1e-9))
        chunks.append(torch.stack([-p[:, 1], p[:, 0], z + z_shift, s["intensity"], lag], 1))
    pts = torch.cat(chunks)
    m = ((pts[:, 0].abs() < HALF_RANGE) & (pts[:, 1].abs() < HALF_RANGE)
         & (pts[:, 2] > Z_RANGE[0]) & (pts[:, 2] < Z_RANGE[1]))
    return pts[m]


# ---------------------------------------------------------------- points -> pillars
class Voxelizer:
    """Hard voxelisation with mmcv's rules (same output): pillars numbered in order of their first
    point, the first MAX_POINTS points of each pillar kept in input order, at most MAX_PILLARS."""

    def __init__(self, max_points=MAX_POINTS, max_pillars=MAX_PILLARS):
        self.max_points, self.max_pillars = max_points, max_pillars
        self.vsize = torch.tensor(VOXEL, dtype=torch.float32)
        self.vmin = torch.tensor([-HALF_RANGE, -HALF_RANGE, Z_RANGE[0]], dtype=torch.float32)
        self.grid = torch.tensor([GRID, GRID, 1])

    def __call__(self, pts):
        dev = pts.device
        c = torch.floor((pts[:, :3] - self.vmin.to(dev)) / self.vsize.to(dev)).long()
        g = self.grid.to(dev)
        pi = torch.nonzero(((c >= 0) & (c < g)).all(1)).squeeze(1)
        c = c[pi]
        n = len(pi)
        key = (c[:, 2] * g[1] + c[:, 1]) * g[0] + c[:, 0]
        ar = torch.arange(n, device=dev)
        perm = torch.argsort(key * n + ar)                 # by pillar, then input order
        sk = key[perm]
        new = torch.ones(n, dtype=torch.bool, device=dev)
        new[1:] = sk[1:] != sk[:-1]
        starts = torch.nonzero(new).squeeze(1)
        grp = torch.cumsum(new.long(), 0) - 1
        first = perm[starts]                               # first point of each pillar
        order = torch.argsort(first)                       # pillars by first appearance
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=dev)
        vid = rank[grp]
        pos = ar - starts[grp]
        keep = (pos < self.max_points) & (vid < self.max_pillars)
        nv = min(len(order), self.max_pillars)
        voxels = pts.new_zeros((nv, self.max_points, pts.shape[1]))
        voxels[vid[keep], pos[keep]] = pts[pi[perm[keep]]]
        cnt = torch.bincount(grp, minlength=len(starts))[order[:nv]]
        vc = c[first[order[:nv]]]
        coors = torch.stack([torch.zeros_like(vc[:, 0]), vc[:, 2], vc[:, 1], vc[:, 0]], 1).int()
        return voxels, cnt.clamp(max=self.max_points).int(), coors


# ---------------------------------------------------------------- network
class PFNLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 64, bias=False)
        self.norm = nn.BatchNorm1d(64, eps=1e-3, momentum=0.01)

    def forward(self, x):
        x = self.linear(x)
        x = self.norm(x.permute(0, 2, 1)).permute(0, 2, 1)
        return F.relu(x).max(dim=1)[0]


class PillarEncoder(nn.Module):
    """mmdet3d PillarFeatureNet (legacy=False): point features + offset to the pillar's point mean
    + offset to the pillar centre, padding zeroed, Linear-BN-ReLU, max over the pillar's points."""

    def __init__(self):
        super().__init__()
        self.pfn_layers = nn.ModuleList([PFNLayer()])
        self.x_offset = VOXEL[0] / 2 - HALF_RANGE
        self.y_offset = VOXEL[1] / 2 - HALF_RANGE

    def forward(self, voxels, num_points, coors):
        n = num_points.to(voxels.dtype).view(-1, 1, 1)
        f_cluster = voxels[:, :, :3] - voxels[:, :, :3].sum(dim=1, keepdim=True) / n
        cx = coors[:, 3].to(voxels.dtype).unsqueeze(1) * VOXEL[0] + self.x_offset
        cy = coors[:, 2].to(voxels.dtype).unsqueeze(1) * VOXEL[1] + self.y_offset
        f_center = torch.stack([voxels[:, :, 0] - cx, voxels[:, :, 1] - cy], dim=2)
        feats = torch.cat([voxels, f_cluster, f_center], dim=2)
        idx = torch.arange(voxels.shape[1], device=voxels.device, dtype=num_points.dtype).view(1, -1)
        mask = (idx < num_points.view(-1, 1)).to(voxels.dtype).unsqueeze(2)
        return self.pfn_layers[0](feats * mask)


def scatter(feats, coors, grid=GRID):
    """Pillar features [P, C] -> BEV image [1, C, grid, grid] (row = y index, column = x index)."""
    canvas = feats.new_zeros((feats.shape[1], grid * grid))
    canvas[:, coors[:, 2].long() * grid + coors[:, 3].long()] = feats.t()
    return canvas.view(1, feats.shape[1], grid, grid)


def _bn(c, eps):
    return nn.BatchNorm2d(c, eps=eps, momentum=0.01)


class SECOND(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        for cin, cout, n in ((64, 64, 3), (64, 128, 5), (128, 256, 5)):
            layers = [nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), _bn(cout, 1e-3), nn.ReLU(inplace=True)]
            for _ in range(n):
                layers += [nn.Conv2d(cout, cout, 3, padding=1, bias=False), _bn(cout, 1e-3), nn.ReLU(inplace=True)]
            blocks.append(nn.Sequential(*layers))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        outs = []
        for b in self.blocks:
            x = b(x)
            outs.append(x)
        return outs


class SECONDFPN(nn.Module):
    def __init__(self):
        super().__init__()
        self.deblocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(64, 128, 2, stride=2, bias=False), _bn(128, 1e-3), nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(128, 128, 1, stride=1, bias=False), _bn(128, 1e-3), nn.ReLU(inplace=True)),
            nn.Sequential(nn.ConvTranspose2d(256, 128, 2, stride=2, bias=False), _bn(128, 1e-3), nn.ReLU(inplace=True)),
        ])

    def forward(self, xs):
        return torch.cat([d(x) for d, x in zip(self.deblocks, xs)], dim=1)


class ConvBNReLU(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn = _bn(cout, 1e-5)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


HEADS = (("reg", 2), ("height", 1), ("dim", 3), ("rot", 2), ("vel", 2))


class SeparateHead(nn.Module):
    def __init__(self, num_cls):
        super().__init__()
        for name, ch in HEADS + (("heatmap", num_cls),):
            setattr(self, name, nn.Sequential(ConvBNReLU(64, 64), nn.Conv2d(64, ch, 3, padding=1, bias=True)))


class CenterHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_conv = ConvBNReLU(384, 64)
        self.task_heads = nn.ModuleList([SeparateHead(len(t)) for t in TASKS])

    def forward(self, x):
        x = self.shared_conv(x)
        outs = {name: [] for name in ("heatmap",) + tuple(n for n, _ in HEADS)}
        for h in self.task_heads:
            for name in outs:
                outs[name].append(getattr(h, name)(x))
        hm = torch.sigmoid(torch.cat(outs["heatmap"], 1))           # [1, 10, 192, 192], class order = CLASSES
        # dim stays log(size): decode() applies exp to the picked cells only (exp over the whole map can
        # overflow FP16 at empty cells)
        return (hm, torch.cat(outs["reg"], 1), torch.cat(outs["height"], 1), torch.cat(outs["dim"], 1),
                torch.cat(outs["rot"], 1), torch.cat(outs["vel"], 1))


class RPN(nn.Module):
    """BEV image [1, 64, 768, 768] -> (heatmap [1,10,H,W] sigmoid, reg [1,12], height [1,6], dim [1,18] log size,
    rot [1,12] (sin, cos), vel [1,12]); per-task channel blocks in TASKS order, H = W = 192."""

    def __init__(self):
        super().__init__()
        self.pts_backbone = SECOND()
        self.pts_neck = SECONDFPN()
        self.pts_bbox_head = CenterHead()

    def forward(self, bev):
        return self.pts_bbox_head(self.pts_neck(self.pts_backbone(bev)))


class CenterPointPillar(nn.Module):
    """Whole model; state_dict keys are the mmdet3d checkpoint's."""

    def __init__(self):
        super().__init__()
        self.pts_voxel_encoder = PillarEncoder()
        self.rpn = RPN()

    def load(self, path, map_location="cpu"):
        sd = torch.load(path, map_location=map_location)
        sd = sd.get("state_dict", sd)
        mine = {}
        for k, v in sd.items():
            mine[k if k.startswith("pts_voxel_encoder.") else "rpn." + k] = v
        missing, unexpected = self.load_state_dict(mine, strict=False)
        missing = [k for k in missing if not k.endswith("num_batches_tracked")]
        assert not missing and not unexpected, (missing, unexpected)
        return self.eval()

    def forward(self, voxels, num_points, coors):
        return self.rpn(scatter(self.pts_voxel_encoder(voxels, num_points, coors), coors))


# ---------------------------------------------------------------- head maps -> boxes
def _gather(feat, ind):
    return feat.gather(1, ind.unsqueeze(2).expand(ind.size(0), ind.size(1), feat.size(2)))


def _map_gather(fmap, ind):
    b, c = fmap.shape[:2]
    return _gather(fmap.permute(0, 2, 3, 1).reshape(b, -1, c), ind)


def circle_nms(xy, scores, thresh, post_max=POST_MAX):
    """Greedy by score; a kept box removes later boxes whose squared centre distance is <= thresh."""
    order = scores.argsort()[::-1].astype(np.int32)
    xs, ys = xy[order, 0], xy[order, 1]
    sup = np.zeros(len(order), bool)
    keep = []
    for i in range(len(order)):
        if sup[i]:
            continue
        keep.append(order[i])
        if len(keep) >= post_max:
            break
        sup[i + 1:] |= (xs[i] - xs[i + 1:]) ** 2 + (ys[i] - ys[i + 1:]) ** 2 <= thresh
    return np.array(keep[:post_max], np.int64)


def decode(outs):
    """mmdet3d CenterPointBBoxCoder + circle NMS. Returns boxes [M, 9] in nuScenes axes as mmdet3d 0.17
    LiDARInstance3DBoxes rows (x, y, z_bottom, w, l, h, yaw, vx, vy), scores [M], labels [M]."""
    hm, reg, hei, dim, rot, vel = [o.float() for o in outs]
    B, _, H, W = hm.shape
    K = MAX_NUM
    res, c0 = [], 0
    for t, names in enumerate(TASKS):
        nc = len(names)
        sl = slice(c0, c0 + nc)
        heat = hm[:, sl]
        top_s, top_i = torch.topk(heat.reshape(B, nc, -1), K)
        top_i = top_i % (H * W)
        ys = (top_i.float() / W).int().float()
        xs = (top_i % W).int().float()
        score, ind = torch.topk(top_s.reshape(B, -1), K)
        cls = (ind.float() / K).int()
        inds = _gather(top_i.reshape(B, -1, 1), ind).reshape(B, K)
        ys = _gather(ys.reshape(B, -1, 1), ind).reshape(B, K, 1)
        xs = _gather(xs.reshape(B, -1, 1), ind).reshape(B, K, 1)
        r = _map_gather(reg[:, 2 * t:2 * t + 2], inds)
        xs = (xs + r[:, :, 0:1]) * OUT_STRIDE * VOXEL[0] - HALF_RANGE
        ys = (ys + r[:, :, 1:2]) * OUT_STRIDE * VOXEL[1] - HALF_RANGE
        rr = _map_gather(rot[:, 2 * t:2 * t + 2], inds)
        yaw = torch.atan2(rr[:, :, 0:1], rr[:, :, 1:2])
        h = _map_gather(hei[:, t:t + 1], inds)
        d = torch.exp(_map_gather(dim[:, 3 * t:3 * t + 3], inds))
        v = _map_gather(vel[:, 2 * t:2 * t + 2], inds)
        box = torch.cat([xs, ys, h, d, yaw, v], dim=2)[0]
        score, cls = score[0], cls[0]
        lim = box.new_tensor(POST_CENTER_RANGE)
        m = (box[:, :3] >= lim[:3]).all(1) & (box[:, :3] <= lim[3:]).all(1) & (score > SCORE_THR)
        box, score, cls = box[m], score[m], cls[m]
        keep = torch.from_numpy(circle_nms(box[:, :2].detach().cpu().numpy(), score.detach().cpu().numpy(),
                                           CIRCLE_NMS[t])).to(box.device)
        res.append((box[keep], score[keep], cls[keep].long() + c0))
        c0 += nc
    boxes = torch.cat([r[0] for r in res])
    boxes[:, 2] = boxes[:, 2] - boxes[:, 5] * 0.5
    return boxes, torch.cat([r[1] for r in res]), torch.cat([r[2] for r in res])


def _corners(b):
    """mmdet3d 0.17 LiDARInstance3DBoxes.corners for rows (x, y, z_bottom, dx, dy, dz, yaw)."""
    u = np.stack(np.unravel_index(np.arange(8), [2] * 3), axis=1)[[0, 1, 3, 2, 4, 5, 7, 6]] - np.array([0.5, 0.5, 0])
    c = b[:, None, 3:6] * u[None]
    s, co = np.sin(b[:, 6]), np.cos(b[:, 6])
    x = c[..., 0] * co[:, None] + c[..., 1] * s[:, None]
    y = -c[..., 0] * s[:, None] + c[..., 1] * co[:, None]
    return np.stack([x, y, c[..., 2]], -1) + b[:, None, :3]


def to_sensor_frame(boxes, scores, labels, z_shift, min_score=SCORE_THR):
    """Decoded boxes -> list of dicts in the sensor frame (x forward, y left, z up): center (box centre),
    size [length, width, height], yaw (0 = +x, about z), vel [vx, vy] m/s, score, label."""
    b = boxes.detach().cpu().double().numpy()
    sc, lb = scores.detach().cpu().numpy(), labels.detach().cpu().numpy()
    if len(b) == 0:
        return []
    cn = _corners(b)
    cc = np.stack([cn[..., 1], -cn[..., 0], cn[..., 2] - z_shift], -1)
    out = []
    for i in np.argsort(-sc, kind="stable"):
        if sc[i] < min_score:
            continue
        c = cc[i]
        ex, ey = c[4] - c[0], c[3] - c[0]
        lx, ly, h = np.linalg.norm(ex), np.linalg.norm(ey), np.linalg.norm(c[1] - c[0])
        ax, L, W = (ex, lx, ly) if lx >= ly else (ey, ly, lx)
        yaw = float(np.arctan2(ax[1], ax[0]))
        v = np.array([b[i, 8], -b[i, 7]])
        if np.linalg.norm(v) > 1.0 and np.dot(v, ax[:2]) < 0:  # point the heading along the motion
            yaw = float(np.arctan2(-ax[1], -ax[0]))
        out.append(dict(label=CLASSES[lb[i]], score=round(float(sc[i]), 4), center=np.round(c.mean(0), 3).tolist(),
                        size=[round(float(L), 3), round(float(W), 3), round(float(h), 3)], yaw=round(yaw, 4),
                        vel=np.round(v, 3).tolist()))
    return out
