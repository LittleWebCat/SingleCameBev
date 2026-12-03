#!/usr/bin/env python3
"""See the nav route (the planner's mapped route) and a refined version of it (local page, 127.0.0.1 only).

The route is MAP/gps_alignment/trajectory_enu.csv: the LiDAR positions of the recording drive, which the planner
follows (tools/route_geometry.Route). The page draws it on the top-down LiDAR map with the aligned HD map's lanes
(MAP/hdmap/hdmap3d_enu.json), coloured by how far it is from the centre of the HD lane it drives in, and lists what
to look at: stretches off the lane centre, stretches on no mapped lane, gaps between recorded positions, and the
distance between the route's end and start.

The refined route moves every recorded position sideways onto the HD lane centre (the offset smoothed over
--smooth-m along the route, then the path smoothed over --path-smooth-m); where the route is on no mapped lane, and
inside intersections (the mapped turn lanes are tighter than the turns as driven; --snap-intersections to snap there
too), it stays as recorded, with the correction faded in and out. It keeps one row per recorded position (same stamps, z and
orientation), so the stop lines, which refer to route rows, stay where they are; distances along the route change
by well under 1 %. "Save refined" writes MAP/gps_alignment/trajectory_enu_refined.csv only: the planner keeps using
trajectory_enu.csv until you replace it (the page shows the command).

  /usr/bin/python3 tools/route_view.py [--map maps/local_gps_recording_002] [--port 8092] [--smooth-m 10]
  /usr/bin/python3 tools/route_view.py --report      # print the analysis and exit
"""
import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path

import numpy as np

from hdmap_lanes import HDMapLanes
from planner_core import inside
from review_landmarks import read_pcd_xyz
from route_geometry import Route

ROOT = Path(__file__).resolve().parents[1]
OFF_CENTRE_M = 0.5  # a stretch this far from the lane centre is listed
MAX_SNAP_M = 2.2  # farther than this from a lane centre: not on that lane


def read_route(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    xy = np.array([[float(r['x_m']), float(r['y_m'])] for r in rows])
    return rows, xy


def arc(xy):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]


def headings(xy, s, half_m=3.0):
    """Direction of travel at each row from the positions about half_m before and after (stops have no direction)."""
    h = np.zeros(len(xy))
    for i in range(len(xy)):
        a = int(np.searchsorted(s, s[i] - half_m))
        b = min(int(np.searchsorted(s, s[i] + half_m)), len(xy) - 1)
        if b == a:
            b = min(a + 1, len(xy) - 1)
            a = max(b - 1, 0)
        h[i] = math.atan2(xy[b, 1] - xy[a, 1], xy[b, 0] - xy[a, 0])
    return h


def smooth_along(values, s, window_m):
    """Mean over +-window_m/2 along s (rows at the same s count once each)."""
    out = np.empty_like(values)
    c = np.r_[0.0, np.cumsum(values)]
    for i in range(len(values)):
        a = int(np.searchsorted(s, s[i] - window_m / 2))
        b = int(np.searchsorted(s, s[i] + window_m / 2, side='right'))
        out[i] = (c[b] - c[a]) / max(b - a, 1)
    return out


def analyse(map_dir, smooth_m=10.0, path_smooth_m=6.0, snap_intersections=False):
    route_file = map_dir / 'gps_alignment/trajectory_enu.csv'
    rows, xy = read_route(route_file)
    s = arc(xy)
    h = headings(xy, s)
    hd_file = map_dir / 'hdmap/hdmap3d_enu.json'
    hd = HDMapLanes(hd_file)
    in_intersection = np.zeros(len(xy), bool)
    for e in json.loads(hd_file.read_text())['layers'].get('intersection', []):
        in_intersection |= inside(xy, np.array(e['points'])[:, :2])
    offset, lane = np.full(len(xy), np.nan), [None] * len(xy)
    for i, (x, y) in enumerate(xy):
        m = hd.match(x, y, h[i])
        if m is not None and abs(m[2]) <= MAX_SNAP_M:
            offset[i], lane[i] = m[2], m[0].id
    on = ~np.isnan(offset)
    # correction: the offset where on a lane, faded to 0 over smooth_m where not (and, unless snap_intersections,
    # inside intersections, where the mapped turn lanes are tighter than the turns as driven); smoothed along the route
    use = on & (snap_intersections | ~in_intersection)
    corr = np.where(use, np.nan_to_num(offset), 0.0)
    weight = smooth_along(use.astype(float), s, smooth_m)
    corr = smooth_along(corr, s, smooth_m) / np.maximum(weight, 1e-6) * np.minimum(weight * 2.0, 1.0)
    nx, ny = -np.sin(h), np.cos(h)  # left of the direction of travel
    refined = xy - np.c_[nx * corr, ny * corr]
    refined = np.c_[smooth_along(refined[:, 0], s, path_smooth_m), smooth_along(refined[:, 1], s, path_smooth_m)]
    ref_off = np.full(len(xy), np.nan)
    for i, (x, y) in enumerate(refined):
        m = hd.match(x, y, h[i])
        if m is not None and abs(m[2]) <= MAX_SNAP_M:
            ref_off[i] = m[2]
    issues = find_issues(s, offset, xy)
    r_old, r_new = Route(np.c_[xy, np.zeros(len(xy))]), Route(np.c_[refined, np.zeros(len(xy))])
    tightest = lambda r: round(float(1.0 / max(np.abs(r.kappa).max(), 1e-6)), 1)
    wiggle = lambda r: float(np.sum(np.abs(np.diff(r.kappa))))  # total curvature change: lower = smoother
    a = np.abs(offset[on])
    summary = {
        'rows': len(xy), 'length_m': round(float(s[-1]), 1), 'refined_length_m': round(float(arc(refined)[-1]), 1),
        'on_lane_pct': round(100 * float(on.mean()), 1),
        'offset_median_m': round(float(np.median(a)), 2), 'offset_p90_m': round(float(np.percentile(a, 90)), 2),
        'offset_max_m': round(float(a.max()), 2),
        'refined_offset_median_m': round(float(np.nanmedian(np.abs(ref_off))), 2),
        'refined_offset_p90_m': round(float(np.nanpercentile(np.abs(ref_off), 90)), 2),
        'moved_median_m': round(float(np.median(np.linalg.norm(refined - xy, axis=1))), 2),
        'moved_max_m': round(float(np.max(np.linalg.norm(refined - xy, axis=1))), 2),
        'curvature_change_recorded': round(wiggle(r_old), 2), 'curvature_change_refined': round(wiggle(r_new), 2),
        'tightest_radius_recorded_m': tightest(r_old), 'tightest_radius_refined_m': tightest(r_new),
        'intersection_rows': int(in_intersection.sum()), 'snap_intersections': bool(snap_intersections),
        'stopped_rows': int(np.sum(np.r_[1.0, np.diff(s)] < 0.05)),
        'end_to_start_m': round(float(np.linalg.norm(xy[-1] - xy[0])), 1)}
    return {'rows': rows, 'xy': xy, 's': s, 'offset': offset, 'lane': lane, 'refined': refined, 'refined_offset': ref_off,
            'issues': issues, 'summary': summary, 'hd': hd, 'route_file': route_file}


def find_issues(s, offset, xy):
    out = []

    def stretches(mask, min_m):
        i = 0
        while i < len(mask):
            if not mask[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            if s[j] - s[i] >= min_m:
                yield i, j
            i = j + 1
    off = np.nan_to_num(offset)
    for i, j in stretches(np.abs(off) > OFF_CENTRE_M, 5.0):
        k = i + int(np.argmax(np.abs(off[i:j + 1])))
        out.append({'kind': 'off centre', 'from_m': round(float(s[i])), 'to_m': round(float(s[j])),
                    'text': f"up to {abs(off[k]):.1f} m {'left' if off[k] > 0 else 'right'} of the lane centre"})
    for i, j in stretches(np.isnan(offset), 10.0):
        out.append({'kind': 'no mapped lane', 'from_m': round(float(s[i])), 'to_m': round(float(s[j])),
                    'text': 'not on any HD-map lane (kept as recorded)'})
    step = np.diff(s)
    for k in np.nonzero(step > 1.5)[0]:
        out.append({'kind': 'gap', 'from_m': round(float(s[k])), 'to_m': round(float(s[k + 1])),
                    'text': f'{step[k]:.1f} m between recorded positions'})
    gap = float(np.linalg.norm(xy[-1] - xy[0]))
    if gap > 2.0:
        out.append({'kind': 'loop', 'from_m': round(float(s[-1])), 'to_m': round(float(s[-1])),
                    'text': f'route ends {gap:.1f} m from its start: not a closed loop'})
    return sorted(out, key=lambda e: e['from_m'])


def page_data(a, map_dir, cell_m=0.5):
    xyz = read_pcd_xyz(map_dir / 'gps_alignment/pointcloud_map_enu.pcd')
    z_route = np.array([float(r['z_m']) for r in a['rows']])
    ground = np.median(z_route) - 1.7
    pts = xyz[(xyz[:, 2] > ground + 0.3) & (xyz[:, 2] < ground + 6.0), :2]
    x0, y0 = np.floor(pts.min(0) / cell_m) * cell_m
    ij = np.floor((pts - [x0, y0]) / cell_m).astype(np.int64)
    w, h = ij.max(0) + 1
    counts = np.bincount(ij[:, 1] * w + ij[:, 0], minlength=w * h)
    occupied = np.nonzero(counts)[0]
    density = np.minimum(255, np.log1p(counts[occupied]) / np.log1p(np.percentile(counts[occupied], 98)) * 255).astype(int)
    lanes = [{'xy': np.round(l.xy[::2], 2).tolist(), 'parking': l.kind != 'VEHICLE'} for l in a['hd'].lanes.values()]
    r = lambda v: [None if not np.isfinite(x) else round(float(x), 2) for x in v]
    return {'cell_m': cell_m, 'origin': [float(x0), float(y0)], 'width': int(w), 'height': int(h),
            'cells': occupied.tolist(), 'density': density.tolist(), 'map': map_dir.name, 'lanes': lanes,
            'route': {'s': r(a['s']), 'x': r(a['xy'][:, 0]), 'y': r(a['xy'][:, 1]), 'off': r(a['offset']),
                      'rx': r(a['refined'][:, 0]), 'ry': r(a['refined'][:, 1]), 'roff': r(a['refined_offset'])},
            'issues': a['issues'], 'summary': a['summary'], 'off_centre_m': OFF_CENTRE_M}


PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Nav route</title>
<style>
:root{--bg:#f6f7f9;--panel:#fff;--ink:#1d2430;--muted:#667085;--line:#d0d5dd;--accent:#1570ef;--ok:#12b76a;--warn:#f79009;--bad:#d92d20;--ref:#06aed4}
@media (prefers-color-scheme:dark){:root{--bg:#0f1218;--panel:#171b23;--ink:#e6e9ef;--muted:#98a2b3;--line:#2c3340;--accent:#53a6ff;--ok:#32d583;--warn:#fdb022;--bad:#f97066;--ref:#22ccee}}
*{box-sizing:border-box}body{margin:0;font:14px system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:10px 16px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}
header h1{font-size:17px;margin:0}header span{color:var(--muted)}
main{display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:12px;padding:12px 16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px}
#map{width:100%;height:62vh;display:block;border-radius:6px;background:#0b0d12;cursor:grab}
#prof{width:100%;height:150px;display:block;cursor:crosshair}
.toggles{display:flex;gap:14px;flex-wrap:wrap;color:var(--muted);font-size:13px;margin-top:8px}
.toggles label{display:flex;gap:5px;align-items:center;cursor:pointer}
.sw{display:inline-block;width:14px;height:4px;border-radius:2px;vertical-align:middle}
#readout{font-variant-numeric:tabular-nums;color:var(--muted);font-size:13px;margin-top:6px;min-height:1.2em}
table{width:100%;border-collapse:collapse}td{padding:5px 4px;border-bottom:1px solid var(--line);font-size:13px;vertical-align:top}
td.num{font-variant-numeric:tabular-nums;white-space:nowrap}
tr.issue{cursor:pointer}tr.issue:hover{background:color-mix(in srgb,var(--accent) 10%,transparent)}
.kind{font-size:11px;padding:1px 6px;border-radius:9px;border:1px solid var(--line);white-space:nowrap}
.stats{display:grid;grid-template-columns:1fr auto auto;gap:3px 12px;font-size:13px;font-variant-numeric:tabular-nums}
.stats .h{color:var(--muted);font-size:12px}
button{padding:7px 12px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--ink);font:inherit;cursor:pointer}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
#status{margin-top:8px;color:var(--muted);font-size:13px;word-break:break-all}
code{font-size:12px;background:var(--bg);padding:1px 4px;border-radius:4px}
</style></head><body>
<header><h1>Nav route</h1><span id="sub"></span></header>
<main>
 <section>
  <div class="card"><canvas id="map"></canvas>
   <div class="toggles">
    <label><input type="checkbox" id="tRec" checked><span class="sw" style="background:linear-gradient(90deg,var(--ok),var(--warn),var(--bad))"></span>recorded route (colour: distance from lane centre)</label>
    <label><input type="checkbox" id="tRef" checked><span class="sw" style="background:var(--ref)"></span>refined route</label>
    <label><input type="checkbox" id="tLanes" checked><span class="sw" style="background:#7a8699"></span>HD-map lane centres</label>
   </div>
   <div id="readout">Scroll to zoom, drag to pan, hover the route for details.</div></div>
  <div class="card" style="margin-top:12px"><canvas id="prof"></canvas>
   <div class="toggles"><span>Distance from the lane centre along the route (left +): recorded in orange, refined in blue; grey band = no mapped lane. Click to jump the map there.</span></div></div>
 </section>
 <aside>
  <div class="card"><strong>Recorded vs refined</strong><div class="stats" id="stats" style="margin-top:8px"></div>
   <div style="display:flex;gap:8px;margin-top:12px"><button id="save" class="primary">Save refined</button></div>
   <div id="status">Saving writes a separate file; the planner keeps the current route until you replace it.</div></div>
  <div class="card" style="margin-top:12px"><strong>To look at</strong><table style="margin-top:6px"><tbody id="issues"></tbody></table></div>
 </aside>
</main>
<script>
const D=__DATA__,R=D.route,S=D.summary,$=id=>document.getElementById(id),dpr=()=>devicePixelRatio;
$('sub').textContent=`${D.map} · ${S.length_m} m · ${S.rows} recorded positions · turns inside intersections ${S.snap_intersections?'snapped to the map':'kept as driven'}`;
$('stats').innerHTML=[['','recorded','refined'],
 ['On an HD-map lane',S.on_lane_pct+' %',''],
 ['From lane centre, median',S.offset_median_m+' m',S.refined_offset_median_m+' m'],
 ['From lane centre, 90 %',S.offset_p90_m+' m',S.refined_offset_p90_m+' m'],
 ['Largest',S.offset_max_m+' m',''],
 ['Wobble (total curvature change)',S.curvature_change_recorded,S.curvature_change_refined],
 ['Tightest turn radius',S.tightest_radius_recorded_m+' m',S.tightest_radius_refined_m+' m'],
 ['Length',S.length_m+' m',S.refined_length_m+' m'],
 ['Moved by refining, median / max','',S.moved_median_m+' / '+S.moved_max_m+' m'],
 ['Stopped (repeated positions)',S.stopped_rows+' rows',''],
 ['End to start',S.end_to_start_m+' m','']].map((r,i)=>r.map(c=>`<div class="${i?'':'h'}">${c}</div>`).join('')).join('');
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const offColour=o=>o===null?'#8a94a6':Math.abs(o)<0.3?css('--ok'):Math.abs(o)<D.off_centre_m?css('--warn'):css('--bad');
// ---- map
const mc=$('map'),mx=mc.getContext('2d');let view={scale:1,ox:0,oy:0},hover=null,focus=null;
const off=document.createElement('canvas');off.width=D.width;off.height=D.height;
{const c=off.getContext('2d'),img=c.createImageData(D.width,D.height);D.cells.forEach((cell,i)=>{const px=cell%D.width,py=D.height-1-Math.floor(cell/D.width),o=(py*D.width+px)*4,g=38+D.density[i]*0.6;
 img.data[o]=g;img.data[o+1]=g;img.data[o+2]=g+8;img.data[o+3]=255});c.putImageData(img,0,0)}
const w2p=(x,y)=>[((x-D.origin[0])/D.cell_m)*view.scale+view.ox,(D.height-(y-D.origin[1])/D.cell_m)*view.scale+view.oy];
function fitTo(xs,ys,pad){const r=mc.getBoundingClientRect();mc.width=r.width*dpr();mc.height=r.height*dpr();
 const px=xs.map(x=>(x-D.origin[0])/D.cell_m),py=ys.map(y=>D.height-(y-D.origin[1])/D.cell_m);
 const x0=Math.min(...px)-pad,x1=Math.max(...px)+pad,y0=Math.min(...py)-pad,y1=Math.max(...py)+pad;
 view.scale=Math.min(mc.width/(x1-x0),mc.height/(y1-y0));view.ox=-x0*view.scale+(mc.width-(x1-x0)*view.scale)/2;view.oy=-y0*view.scale+(mc.height-(y1-y0)*view.scale)/2;draw()}
const fit=()=>fitTo(R.x,R.y,40);
function line(xs,ys,colour,width,dash){mx.strokeStyle=colour;mx.lineWidth=width;mx.setLineDash(dash||[]);mx.beginPath();
 xs.forEach((x,i)=>{const[p,q]=w2p(x,ys[i]);i?mx.lineTo(p,q):mx.moveTo(p,q)});mx.stroke();mx.setLineDash([])}
function draw(){mx.setTransform(1,0,0,1,0,0);mx.fillStyle='#0b0d12';mx.fillRect(0,0,mc.width,mc.height);mx.imageSmoothingEnabled=false;
 mx.drawImage(off,view.ox,view.oy,D.width*view.scale,D.height*view.scale);const lw=Math.max(2,view.scale*1.6);
 if($('tLanes').checked)for(const l of D.lanes){line(l.xy.map(p=>p[0]),l.xy.map(p=>p[1]),l.parking?'rgba(122,134,153,.35)':'rgba(150,162,182,.75)',Math.max(1,lw*0.35),[6,5])}
 if(focus){mx.strokeStyle='rgba(255,255,255,.18)';mx.lineWidth=lw*6;mx.beginPath();R.s.forEach((s,i)=>{if(s<focus[0]-2||s>focus[1]+2)return;const[p,q]=w2p(R.x[i],R.y[i]);mx.lineTo(p,q)});mx.stroke()}
 if($('tRec').checked)for(let i=1;i<R.s.length;i++){const[a,b]=w2p(R.x[i-1],R.y[i-1]),[c,d]=w2p(R.x[i],R.y[i]);mx.strokeStyle=offColour(R.off[i]);mx.lineWidth=lw;mx.beginPath();mx.moveTo(a,b);mx.lineTo(c,d);mx.stroke()}
 if($('tRef').checked)line(R.rx,R.ry,css('--ref'),Math.max(1.5,lw*0.6),[]);
 mx.font=`${12*dpr()}px system-ui`;mx.textBaseline='middle';mx.fillStyle='#fff';
 let next=0;R.s.forEach((s,i)=>{if(s<next)return;next+=100;const[p,q]=w2p(R.x[i],R.y[i]);mx.beginPath();mx.arc(p,q,3*dpr(),0,7);mx.fill();mx.fillText(` ${Math.round(s)} m`,p+4,q)});
 const[sp,sq]=w2p(R.x[0],R.y[0]),[ep,eq]=w2p(R.x[R.x.length-1],R.y[R.y.length-1]);mx.fillStyle=css('--ok');mx.fillText(' start',sp+6,sq-12);mx.fillStyle=css('--bad');mx.fillText(' end',ep+6,eq+12);
 for(const e of D.issues){const i=idx((e.from_m+e.to_m)/2);const[p,q]=w2p(R.x[i],R.y[i]);mx.strokeStyle='#fff';mx.lineWidth=1.5*dpr();mx.beginPath();mx.arc(p,q,7*dpr(),0,7);mx.stroke()}
 if(hover!==null){const[p,q]=w2p(R.x[hover],R.y[hover]);mx.fillStyle='#fff';mx.beginPath();mx.arc(p,q,5*dpr(),0,7);mx.fill();
  if($('tRef').checked){const[r1,r2]=w2p(R.rx[hover],R.ry[hover]);mx.strokeStyle='#fff';mx.lineWidth=1;mx.beginPath();mx.moveTo(p,q);mx.lineTo(r1,r2);mx.stroke()}}}
function idx(s){let lo=0,hi=R.s.length-1;while(lo<hi){const m=(lo+hi)>>1;R.s[m]<s?lo=m+1:hi=m}return lo}
function nearest(px,py){let best=null,bd=1e18;for(let i=0;i<R.s.length;i++){const[p,q]=w2p(R.x[i],R.y[i]),d=(p-px)**2+(q-py)**2;if(d<bd){bd=d;best=i}}
 return Math.sqrt(bd)<20*dpr()?best:null}
const fmt=v=>v===null?'no lane':`${v>0?'+':''}${v.toFixed(2)} m`;
function show(i){hover=i;$('readout').textContent=i===null?'Scroll to zoom, drag to pan, hover the route for details.':
 `${R.s[i].toFixed(1)} m along the route (row ${i}) · from lane centre: recorded ${fmt(R.off[i])}, refined ${fmt(R.roff[i])} · moved ${Math.hypot(R.rx[i]-R.x[i],R.ry[i]-R.y[i]).toFixed(2)} m`;draw();drawProf()}
let drag=null;mc.addEventListener('mousedown',e=>{drag={x:e.clientX,y:e.clientY,ox:view.ox,oy:view.oy}});
addEventListener('mouseup',()=>drag=null);
mc.addEventListener('mousemove',e=>{if(drag){view.ox=drag.ox+(e.clientX-drag.x)*dpr();view.oy=drag.oy+(e.clientY-drag.y)*dpr();draw();return}
 const r=mc.getBoundingClientRect();show(nearest((e.clientX-r.left)*dpr(),(e.clientY-r.top)*dpr()))});
mc.addEventListener('wheel',e=>{e.preventDefault();const r=mc.getBoundingClientRect(),px=(e.clientX-r.left)*dpr(),py=(e.clientY-r.top)*dpr(),k=e.deltaY<0?1.2:1/1.2;
 view.ox=px-(px-view.ox)*k;view.oy=py-(py-view.oy)*k;view.scale*=k;draw()},{passive:false});
['tRec','tRef','tLanes'].forEach(id=>$(id).onchange=draw);
function zoomTo(a,b){focus=[a,b];const i=idx(a),j=Math.max(idx(b),i+1),xs=R.x.slice(i,j+1),ys=R.y.slice(i,j+1);fitTo(xs,ys,60);drawProf()}
// ---- profile
const pc=$('prof'),px=pc.getContext('2d');
function drawProf(){const r=pc.getBoundingClientRect();pc.width=r.width*dpr();pc.height=r.height*dpr();const W=pc.width,H=pc.height,L=36*dpr(),B=20*dpr(),T=6*dpr(),lim=2.2;
 const L_=R.s[R.s.length-1],X=s=>L+(W-L-8)*s/L_,Y=v=>T+(H-T-B)*(0.5-v/(2*lim));px.clearRect(0,0,W,H);px.font=`${11*dpr()}px system-ui`;
 px.strokeStyle=css('--line');px.fillStyle=css('--muted');for(const v of [-2,-1,0,1,2]){px.beginPath();px.moveTo(L,Y(v));px.lineTo(W-8,Y(v));px.stroke();px.fillText((v>0?'+':'')+v,6,Y(v)+4)}
 for(let s=0;s<=L_;s+=100)px.fillText(s,X(s)-8,H-5);
 px.fillStyle='rgba(138,148,166,.22)';R.s.forEach((s,i)=>{if(R.off[i]===null&&i)px.fillRect(X(R.s[i-1]),T,Math.max(1,X(s)-X(R.s[i-1])),H-T-B)});
 px.fillStyle='rgba(217,45,32,.08)';px.fillRect(L,Y(lim),W-L-8,Y(D.off_centre_m)-Y(lim));px.fillRect(L,Y(-D.off_centre_m),W-L-8,Y(-lim)-Y(-D.off_centre_m));
 if(focus){px.fillStyle='rgba(83,166,255,.18)';px.fillRect(X(focus[0]),T,Math.max(2,X(focus[1])-X(focus[0])),H-T-B)}
 const plot=(vals,colour)=>{px.strokeStyle=colour;px.lineWidth=1.6*dpr();px.beginPath();let pen=false;vals.forEach((v,i)=>{if(v===null){pen=false;return}
  const p=X(R.s[i]),q=Y(Math.max(-lim,Math.min(lim,v)));pen?px.lineTo(p,q):px.moveTo(p,q);pen=true});px.stroke()};
 plot(R.off,css('--warn'));plot(R.roff,css('--ref'));
 if(hover!==null){px.strokeStyle=css('--ink');px.lineWidth=1;px.beginPath();px.moveTo(X(R.s[hover]),T);px.lineTo(X(R.s[hover]),H-B);px.stroke()}
 pc.onclick=e=>{const rr=pc.getBoundingClientRect(),s=((e.clientX-rr.left)*dpr()-L)/(W-L-8)*L_;if(s>=0&&s<=L_){zoomTo(s-25,s+25);show(idx(s))}}}
// ---- issues, save
$('issues').innerHTML=D.issues.length?D.issues.map((e,k)=>`<tr class="issue" data-k="${k}"><td class="num">${e.from_m}${e.to_m!==e.from_m?'–'+e.to_m:''} m</td><td><span class="kind">${e.kind}</span><br>${e.text}</td></tr>`).join(''):'<tr><td>Nothing to flag.</td></tr>';
document.querySelectorAll('tr.issue').forEach(tr=>tr.onclick=()=>{const e=D.issues[+tr.dataset.k];zoomTo(e.from_m-15,e.to_m+15)});
$('save').onclick=async()=>{try{const r=await fetch('/save',{method:'POST'}),j=await r.json();
 $('status').innerHTML=r.ok?`Saved <code>${j.file}</code>. The planner still uses the current route. To use the refined one: <code>${j.use}</code>`:`Not saved: ${j.error}`}catch(e){$('status').textContent='Not saved: '+e}};
addEventListener('resize',()=>{fit();drawProf()});addEventListener('keydown',e=>{if(e.key==='Escape'){focus=null;fit();drawProf()}});fit();drawProf();
</script></body></html>'''


def write_refined(a, out):
    tmp = out.with_suffix('.csv.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(a['rows'][0]))
        w.writeheader()
        for row, (x, y) in zip(a['rows'], a['refined']):
            w.writerow({**row, 'x_m': repr(float(x)), 'y_m': repr(float(y))})
    tmp.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--map', type=Path, default=ROOT / 'maps/local_gps_recording_002')
    parser.add_argument('--port', type=int, default=8092)
    parser.add_argument('--smooth-m', type=float, default=10.0, help='the lane-centre correction is averaged over this length')
    parser.add_argument('--path-smooth-m', type=float, default=6.0, help='the refined path is averaged over this length')
    parser.add_argument('--snap-intersections', action='store_true',
                        help='also move the route onto the mapped turn lanes inside intersections (default: turns as driven)')
    parser.add_argument('--report', action='store_true', help='print the analysis and exit')
    args = parser.parse_args()
    a = analyse(args.map, args.smooth_m, args.path_smooth_m, args.snap_intersections)
    print(json.dumps(a['summary'], indent=1))
    for e in a['issues']:
        print(f"  {e['from_m']:5d}-{e['to_m']:5d} m  {e['kind']:15s} {e['text']}")
    if args.report:
        return
    page = PAGE.replace('__DATA__', json.dumps(page_data(a, args.map))).encode()
    out = args.map / 'gps_alignment/trajectory_enu_refined.csv'

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, body, kind='application/json'):
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200, page, 'text/html; charset=utf-8') if self.path in ('/', '/index.html') else self.reply(404, b'{}')

        def do_POST(self):
            if self.path != '/save':
                return self.reply(404, b'{}')
            try:
                write_refined(a, out)
            except OSError as error:
                return self.reply(500, json.dumps({'error': str(error)}).encode())
            current = a['route_file']
            use = f'cp {current.relative_to(ROOT)} {current.relative_to(ROOT)}.orig && cp {out.relative_to(ROOT)} {current.relative_to(ROOT)}'
            print(f'Saved {out}', flush=True)
            self.reply(200, json.dumps({'file': str(out.relative_to(ROOT)), 'use': use}).encode())

    print(f'Nav route page: http://127.0.0.1:{args.port}/', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
