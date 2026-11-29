#!/usr/bin/env python3
"""Road-height grid of a saved map, for ground-normalised LiDAR detection (ROS-free; numpy + scipy).

From MAP/gps_alignment/pointcloud_map_enu.pcd: per --cell-m cell the --percentile-th lowest point height (the road
or ground under walls, poles, trees and cars), then cells sticking out above their neighbourhood's median by more
than --max-step-m (a car roof or a wall where no ground was seen) are replaced by that median, the grid is smoothed
(3 x 3 median), cells with no points are filled from the nearest measured cell and the grid is smoothed (Gaussian,
--smooth-sigma cells). Defaults tuned on the CenterPoint-FT sample clip (best recall / fewest extra boxes of the settings
tried: 163 / 184 confident reference boxes, 8 extra, against 139 / 14 without a road map). Writes MAP/ground_z_enu.npz:
origin (x, y of cell 0,0), cell size, the grid of road heights z (enu, metres) and a mask of measured cells.

Used by tools/centerpoint_ft_detector.py: a point's normalised height is its height above the road under it,
minus the LiDAR's mounting height (so far roads look flat, as in training).

  /usr/bin/python3 tools/build_ground_grid.py [--map maps/local_gps_recording_002]
"""
import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]


def read_pcd_xyz(path):
    with open(path, 'rb') as f:
        header = {}
        while True:
            line = f.readline().decode('ascii', 'replace').strip()
            key, _, value = line.partition(' ')
            header[key] = value
            if key == 'DATA':
                break
        fields = header['FIELDS'].split()
        data = np.frombuffer(f.read(), np.float32).reshape(int(header['POINTS']), len(fields))
    return data[:, [fields.index('x'), fields.index('y'), fields.index('z')]].astype(np.float64)


class GroundGrid:
    """Road height (enu z) at enu x, y from a saved grid."""

    def __init__(self, path):
        g = np.load(path)
        self.origin, self.cell, self.z = g['origin'].astype(float), float(g['cell']), g['z'].astype(np.float32)

    def __call__(self, x, y):
        i = np.clip(((np.asarray(y) - self.origin[1]) / self.cell).astype(np.int64), 0, self.z.shape[0] - 1)
        j = np.clip(((np.asarray(x) - self.origin[0]) / self.cell).astype(np.int64), 0, self.z.shape[1] - 1)
        return self.z[i, j]


def build(xyz, cell=1.0, percentile=10.0, max_step=0.3, margin=90.0, sigma=2.0):
    """(origin, grid of road z, measured mask) from map points (enu)."""
    c = cell
    x0, y0 = np.floor(xyz[:, :2].min(0) / c) * c - margin
    w, h = (np.ceil((xyz[:, :2].max(0) + margin - (x0, y0)) / c)).astype(int)
    j = ((xyz[:, 0] - x0) / c).astype(np.int64)
    i = ((xyz[:, 1] - y0) / c).astype(np.int64)
    key = i * w + j
    order = np.lexsort((xyz[:, 2], key))  # by cell, then height
    k, z = key[order], xyz[order, 2]
    starts = np.r_[0, np.nonzero(np.diff(k))[0] + 1]
    counts = np.diff(np.r_[starts, len(k)])
    pick = starts + np.minimum((counts * percentile / 100).astype(int), counts - 1)
    grid = np.full(h * w, np.nan)
    grid[k[starts]] = z[pick]
    grid = grid.reshape(h, w)
    measured = np.isfinite(grid)
    # neighbourhood median (5 x 5) of measured cells; cells far above it saw no ground
    filled = np.where(measured, grid, np.nanmedian(grid))
    med = ndimage.median_filter(filled, 5)
    high = measured & (grid > med + max_step)
    grid[high] = med[high]
    # fill the gaps from the nearest measured cell, then smooth
    idx = ndimage.distance_transform_edt(~measured, return_distances=False, return_indices=True)
    grid = ndimage.median_filter(grid[tuple(idx)], 3)
    if sigma:
        grid = ndimage.gaussian_filter(grid, sigma)
    return np.array([x0, y0]), grid.astype(np.float32), measured, int(high.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--map', type=Path, default=ROOT / 'maps/local_gps_recording_002')
    parser.add_argument('--cell-m', type=float, default=1.0)
    parser.add_argument('--percentile', type=float, default=10.0)
    parser.add_argument('--max-step-m', type=float, default=0.3)
    parser.add_argument('--margin-m', type=float, default=90.0, help='grid extends this far beyond the map points')
    parser.add_argument('--smooth-sigma', type=float, default=2.0, help='Gaussian smoothing in cells after filling')
    args = parser.parse_args()
    xyz = read_pcd_xyz(args.map / 'gps_alignment/pointcloud_map_enu.pcd')
    origin, grid, measured, n_high = build(xyz, args.cell_m, args.percentile, args.max_step_m, args.margin_m, args.smooth_sigma)
    out = args.map / 'ground_z_enu.npz'
    np.savez_compressed(out, origin=origin, cell=args.cell_m, z=grid, measured=measured)
    print(f'{grid.shape[1]} x {grid.shape[0]} cells of {args.cell_m} m ({measured.mean() * 100:.0f} % measured, {n_high} high '
          f'cells replaced); road z {np.percentile(grid[measured], 5):.2f} .. {np.percentile(grid[measured], 95):.2f} m -> {out}')


if __name__ == '__main__':
    main()
