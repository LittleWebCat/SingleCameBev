#!/usr/bin/env python3
"""Set your own maximum speed for each part of the mapped route (local page, 127.0.0.1 only).

The page shows the route on a top-down LiDAR map and as a speed profile along the route: the automatic limit
(planner cap, curves, turns; planner_core.PlannerConfig defaults) in grey and the limit with your zones in colour,
plus stop signs and signalized intersections. Click two points on the route or the profile (or type the distances)
to select a stretch, enter its maximum speed in mph, Add, then Save. Saving writes MAP/speed_zones.json:

  {"zones": [{"from_m": 120, "to_m": 260, "max_mph": 5, "note": "school"}], "route_length_m": ..., "updated_utc": ...}

from / to are metres along the mapped route (tools/route_geometry.Route, the planner's s). tools/route_planner.py reads
the file at start and reloads it within a second of every save, also while driving; zones only ever lower the speed
(the planner, and with it the DBW bridge, takes the lowest of cap, curve, turn and zone), and the plan slows before a
zone with the comfort deceleration. Overlapping zones: the lower limit wins.

  /usr/bin/python3 tools/speed_zones.py [--map maps/local_gps_recording_002] [--port 8091]
  /usr/bin/python3 tools/speed_zones.py --list      # print the saved zones and exit
"""
import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path

import numpy as np

from planner_core import PlannerConfig, load_signals, load_speed_zones, load_stops, road_speed
from review_landmarks import read_pcd_xyz
from route_geometry import Route

ROOT = Path(__file__).resolve().parents[1]
MPH = 0.44704


def build_data(map_dir, cell_m=0.5):
    route = Route(map_dir / 'gps_alignment/trajectory_enu.csv')
    cfg = PlannerConfig()
    s = np.arange(0.0, route.length, 1.0)
    x, y, z, _, kap = route.at(s)
    auto = road_speed(cfg, kap)
    xyz = read_pcd_xyz(map_dir / 'gps_alignment/pointcloud_map_enu.pcd')
    ground = np.median(z) - 1.7
    pts = xyz[(xyz[:, 2] > ground + 0.3) & (xyz[:, 2] < ground + 6.0), :2]
    x0, y0 = np.floor(pts.min(0) / cell_m) * cell_m
    ij = np.floor((pts - [x0, y0]) / cell_m).astype(np.int64)
    w, h = ij.max(0) + 1
    counts = np.bincount(ij[:, 1] * w + ij[:, 0], minlength=w * h)
    occupied = np.nonzero(counts)[0]
    density = np.minimum(255, np.log1p(counts[occupied]) / np.log1p(np.percentile(counts[occupied], 98)) * 255).astype(int)
    stops = [{'s': round(st['line_s'], 1), 'label': f"stop sign #{st['id']}"} for st in load_stops(route, map_dir, cfg)]
    stops += [{'s': round(sg['line_s'], 1), 'label': f"traffic light (intersection {sg['id']})"}
              for sg in load_signals(route, map_dir, cfg)]
    zones_file = map_dir / 'speed_zones.json'
    zones = json.loads(zones_file.read_text()).get('zones', []) if zones_file.exists() else []
    return {'cell_m': cell_m, 'origin': [float(x0), float(y0)], 'width': int(w), 'height': int(h),
            'cells': occupied.tolist(), 'density': density.tolist(), 'map': map_dir.name,
            'route': {'s': s.round(1).tolist(), 'x': np.round(x, 2).tolist(), 'y': np.round(y, 2).tolist(),
                      'auto_mph': np.round(auto / MPH, 2).tolist()},
            'length': round(route.length, 1), 'cap_mph': round(cfg.max_speed_mps / MPH, 2),
            'turn_g': cfg.turn_lateral_accel_mps2, 'marks': stops, 'zones': zones}


def validate(zones, length):
    out = []
    for z in zones:
        a, b, mph = float(z['from_m']), float(z['to_m']), float(z['max_mph'])
        if not all(math.isfinite(v) for v in (a, b, mph)):
            raise ValueError('numbers only')
        if not 0 <= a < b <= length + 1:
            raise ValueError(f'zone {a:.0f}-{b:.0f} m: need 0 <= from < to <= {length:.0f} m')
        if not 0 <= mph <= 40:
            raise ValueError(f'zone {a:.0f}-{b:.0f} m: max speed must be 0..40 mph')
        out.append({'from_m': round(a, 1), 'to_m': round(b, 1), 'max_mph': round(mph, 2), 'note': str(z.get('note', ''))[:80]})
    return sorted(out, key=lambda z: z['from_m'])


PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Route speed zones</title>
<style>
:root{--bg:#f6f7f9;--panel:#fff;--ink:#1d2430;--muted:#667085;--line:#d0d5dd;--accent:#1570ef;--sel:#06aed4;--danger:#d92d20}
@media (prefers-color-scheme:dark){:root{--bg:#0f1218;--panel:#171b23;--ink:#e6e9ef;--muted:#98a2b3;--line:#2c3340;--accent:#53a6ff;--sel:#22ccee;--danger:#f97066}}
*{box-sizing:border-box}body{margin:0;font:14px system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:10px 16px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}
header h1{font-size:17px;margin:0}header span{color:var(--muted)}
main{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:12px;padding:12px 16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px}
#map{width:100%;height:58vh;display:block;border-radius:6px;cursor:crosshair;background:#0b0d12}
#prof{width:100%;height:170px;display:block;cursor:crosshair}
label{display:block;color:var(--muted);font-size:12px;margin-top:8px}
input{width:100%;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);font:inherit}
.row{display:flex;gap:8px}.row>div{flex:1}
button{padding:7px 12px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--ink);font:inherit;cursor:pointer}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}button.del{color:var(--danger)}
table{width:100%;border-collapse:collapse;margin-top:6px}td,th{padding:5px 4px;border-bottom:1px solid var(--line);text-align:left;font-size:13px}
th{color:var(--muted);font-weight:500}td input{padding:3px 5px;width:64px}
#status{margin-top:8px;color:var(--muted);min-height:1.2em}.hint{color:var(--muted);font-size:12px;margin:6px 0 0}
.legend{display:flex;gap:6px;align-items:center;color:var(--muted);font-size:12px;margin-top:6px}
.bar{height:8px;width:140px;border-radius:4px;background:linear-gradient(90deg,#d92d20,#f79009,#eaaa08,#12b76a)}
</style></head><body>
<header><h1>Route speed zones</h1><span id="sub"></span></header>
<main>
 <section>
  <div class="card"><canvas id="map"></canvas>
   <div class="legend"><span>limit</span><span id="lo">0</span><div class="bar"></div><span id="hi"></span><span>mph &middot; scroll to zoom, drag to pan, click the route twice to select a stretch</span></div></div>
  <div class="card" style="margin-top:12px"><canvas id="prof"></canvas>
   <p class="hint">Speed profile along the route: grey = automatic limit (cap, curves, turns), colour = with your zones. Click twice to select.</p></div>
 </section>
 <aside class="card">
  <strong>New zone</strong>
  <div class="row"><div><label for="from">From (m along route)</label><input id="from" type="number" step="1"></div>
   <div><label for="to">To (m)</label><input id="to" type="number" step="1"></div></div>
  <div class="row"><div><label for="mph">Max speed (mph)</label><input id="mph" type="number" step="0.5" min="0" max="40" value="5"></div>
   <div><label for="note">Note</label><input id="note" placeholder="optional"></div></div>
  <div style="display:flex;gap:8px;margin-top:10px"><button id="add" class="primary">Add zone</button><button id="clearsel">Clear selection</button></div>
  <p class="hint">Zones only lower the speed. Overlaps: the lower limit wins. The planner reloads the saved file within a second.</p>
  <strong style="display:block;margin-top:14px">Zones</strong>
  <table><thead><tr><th>From</th><th>To</th><th>mph</th><th>Note</th><th></th></tr></thead><tbody id="rows"></tbody></table>
  <div style="display:flex;gap:8px;margin-top:10px"><button id="save" class="primary">Save</button><button id="revert">Revert</button></div>
  <div id="status"></div>
 </aside>
</main>
<script>
const D=__DATA__;const R=D.route;let Z=JSON.parse(JSON.stringify(D.zones));const saved=JSON.stringify(Z);
let sel=[null,null];const $=id=>document.getElementById(id);
$('sub').textContent=`${D.map} · route ${D.length} m · planner cap ${D.cap_mph} mph · turns at ${D.turn_g} m/s² sideways`;
$('hi').textContent=Math.ceil(D.cap_mph);
const limitAt=i=>{let v=R.auto_mph[i];for(const z of Z)if(R.s[i]>=z.from_m&&R.s[i]<=z.to_m)v=Math.min(v,z.max_mph);return v};
const colour=v=>{const f=Math.max(0,Math.min(1,v/D.cap_mph));const st=[[217,45,32],[247,144,9],[234,170,8],[18,183,106]];
 const k=Math.min(2,Math.floor(f*3)),t=f*3-k,a=st[k],b=st[k+1];return `rgb(${a.map((c,j)=>Math.round(c+(b[j]-c)*t)).join(',')})`};
const nearestIdx=s=>Math.max(0,Math.min(R.s.length-1,Math.round(s)));
// ---- map
const mc=$('map'),mx=mc.getContext('2d');let view={scale:1,ox:0,oy:0};const off=document.createElement('canvas');
off.width=D.width;off.height=D.height;{const c=off.getContext('2d'),img=c.createImageData(D.width,D.height);
 D.cells.forEach((cell,i)=>{const px=cell%D.width,py=D.height-1-Math.floor(cell/D.width),o=(py*D.width+px)*4,g=40+D.density[i]*0.7;
  img.data[o]=g;img.data[o+1]=g;img.data[o+2]=g+10;img.data[o+3]=255});c.putImageData(img,0,0)}
const w2p=(x,y)=>[((x-D.origin[0])/D.cell_m)*view.scale+view.ox,(D.height-(y-D.origin[1])/D.cell_m)*view.scale+view.oy];
function fit(){const r=mc.getBoundingClientRect();mc.width=r.width*devicePixelRatio;mc.height=r.height*devicePixelRatio;
 const xs=R.x.map(x=>(x-D.origin[0])/D.cell_m),ys=R.y.map(y=>D.height-(y-D.origin[1])/D.cell_m);
 const x0=Math.min(...xs)-40,x1=Math.max(...xs)+40,y0=Math.min(...ys)-40,y1=Math.max(...ys)+40;
 view.scale=Math.min(mc.width/(x1-x0),mc.height/(y1-y0));view.ox=-x0*view.scale+(mc.width-(x1-x0)*view.scale)/2;
 view.oy=-y0*view.scale+(mc.height-(y1-y0)*view.scale)/2;draw()}
function draw(){mx.setTransform(1,0,0,1,0,0);mx.fillStyle='#0b0d12';mx.fillRect(0,0,mc.width,mc.height);
 mx.imageSmoothingEnabled=false;mx.drawImage(off,view.ox,view.oy,D.width*view.scale,D.height*view.scale);
 const lw=Math.max(3,view.scale*2.2)*devicePixelRatio/devicePixelRatio;
 for(let i=1;i<R.s.length;i++){const[a,b]=w2p(R.x[i-1],R.y[i-1]),[c,d]=w2p(R.x[i],R.y[i]);const v=limitAt(i);
  const inZone=Z.some(z=>R.s[i]>=z.from_m&&R.s[i]<=z.to_m);mx.strokeStyle=colour(v);mx.lineWidth=inZone?lw*2:lw;
  mx.beginPath();mx.moveTo(a,b);mx.lineTo(c,d);mx.stroke()}
 if(sel[0]!==null){const a=Math.min(...sel.filter(v=>v!==null)),b=Math.max(...sel.filter(v=>v!==null));
  mx.strokeStyle=getComputedStyle(document.documentElement).getPropertyValue('--sel');mx.lineWidth=lw*1.2;mx.setLineDash([8,6]);mx.beginPath();
  for(let s=Math.round(a);s<=Math.round(b);s++){const[p,q]=w2p(R.x[nearestIdx(s)],R.y[nearestIdx(s)]);s===Math.round(a)?mx.moveTo(p,q):mx.lineTo(p,q)}
  mx.stroke();mx.setLineDash([]);for(const s of sel.filter(v=>v!==null)){const[p,q]=w2p(R.x[nearestIdx(s)],R.y[nearestIdx(s)]);
   mx.fillStyle='#fff';mx.beginPath();mx.arc(p,q,lw*1.6,0,7);mx.fill()}}
 mx.font=`${12*devicePixelRatio}px system-ui`;mx.textBaseline='middle';
 for(let s=0;s<R.s.length;s+=100){const[p,q]=w2p(R.x[s],R.y[s]);mx.fillStyle='#fff';mx.beginPath();mx.arc(p,q,3*devicePixelRatio,0,7);mx.fill();
  mx.fillText(` ${s} m`,p+4,q)}
 for(const m of D.marks){const[p,q]=w2p(R.x[nearestIdx(m.s)],R.y[nearestIdx(m.s)]);mx.fillStyle=m.label.startsWith('stop')?'#f04438':'#fdb022';
  mx.fillRect(p-5*devicePixelRatio,q-5*devicePixelRatio,10*devicePixelRatio,10*devicePixelRatio)}}
function routeAt(px,py){let best=null,bd=1e9;for(let i=0;i<R.s.length;i++){const[p,q]=w2p(R.x[i],R.y[i]);const d=(p-px)**2+(q-py)**2;
 if(d<bd){bd=d;best=i}}return Math.sqrt(bd)<25*devicePixelRatio?R.s[best]:null}
let drag=null;mc.addEventListener('mousedown',e=>{drag={x:e.clientX,y:e.clientY,ox:view.ox,oy:view.oy,moved:false}});
addEventListener('mousemove',e=>{if(!drag)return;const dx=(e.clientX-drag.x)*devicePixelRatio,dy=(e.clientY-drag.y)*devicePixelRatio;
 if(Math.abs(dx)+Math.abs(dy)>4)drag.moved=true;view.ox=drag.ox+dx;view.oy=drag.oy+dy;if(drag.moved)draw()});
addEventListener('mouseup',e=>{if(drag&&!drag.moved&&e.target===mc){const r=mc.getBoundingClientRect();
 const s=routeAt((e.clientX-r.left)*devicePixelRatio,(e.clientY-r.top)*devicePixelRatio);if(s!==null)pick(s)}drag=null});
mc.addEventListener('wheel',e=>{e.preventDefault();const r=mc.getBoundingClientRect(),px=(e.clientX-r.left)*devicePixelRatio,py=(e.clientY-r.top)*devicePixelRatio;
 const k=e.deltaY<0?1.2:1/1.2;view.ox=px-(px-view.ox)*k;view.oy=py-(py-view.oy)*k;view.scale*=k;draw()},{passive:false});
// ---- profile
const pc=$('prof'),px=pc.getContext('2d');
function drawProf(){const r=pc.getBoundingClientRect();pc.width=r.width*devicePixelRatio;pc.height=r.height*devicePixelRatio;
 const W=pc.width,H=pc.height,L=40*devicePixelRatio,B=22*devicePixelRatio,T=8*devicePixelRatio,top=Math.ceil(D.cap_mph+1);
 const X=s=>L+(W-L-8)*s/D.length,Y=v=>T+(H-T-B)*(1-v/top);const css=getComputedStyle(document.documentElement);
 px.clearRect(0,0,W,H);px.font=`${11*devicePixelRatio}px system-ui`;px.fillStyle=css.getPropertyValue('--muted');px.strokeStyle=css.getPropertyValue('--line');
 for(let v=0;v<=top;v+=2){px.beginPath();px.moveTo(L,Y(v));px.lineTo(W-8,Y(v));px.stroke();px.fillText(v,6,Y(v)+4)}
 for(let s=0;s<=D.length;s+=100)px.fillText(s,X(s)-8,H-6);
 for(const z of Z){px.fillStyle='rgba(21,112,239,.12)';px.fillRect(X(z.from_m),T,X(z.to_m)-X(z.from_m),H-T-B)}
 if(sel[0]!==null){const v=sel.filter(s=>s!==null);px.fillStyle='rgba(6,174,212,.22)';px.fillRect(X(Math.min(...v)),T,Math.max(2,X(Math.max(...v))-X(Math.min(...v))),H-T-B)}
 px.lineWidth=1.5*devicePixelRatio;px.strokeStyle='#98a2b3';px.beginPath();R.s.forEach((s,i)=>i?px.lineTo(X(s),Y(R.auto_mph[i])):px.moveTo(X(s),Y(R.auto_mph[i])));px.stroke();
 px.lineWidth=2.5*devicePixelRatio;for(let i=1;i<R.s.length;i++){px.strokeStyle=colour(limitAt(i));px.beginPath();px.moveTo(X(R.s[i-1]),Y(limitAt(i-1)));px.lineTo(X(R.s[i]),Y(limitAt(i)));px.stroke()}
 for(const m of D.marks){px.fillStyle=m.label.startsWith('stop')?'#f04438':'#fdb022';px.fillRect(X(m.s)-2,T,4,H-T-B)}
 pc.onclick=e=>{const rr=pc.getBoundingClientRect(),s=((e.clientX-rr.left)*devicePixelRatio-L)/(W-L-8)*D.length;if(s>=0&&s<=D.length)pick(Math.round(s))}}
// ---- selection, zones
function pick(s){if(sel[0]===null||sel[1]!==null)sel=[s,null];else sel=[sel[0],s];const v=sel.filter(x=>x!==null);
 $('from').value=Math.round(Math.min(...v));$('to').value=sel[1]===null?'':Math.round(Math.max(...v));redraw()}
['from','to'].forEach(id=>$(id).addEventListener('input',()=>{const a=parseFloat($('from').value),b=parseFloat($('to').value);
 sel=[isFinite(a)?a:null,isFinite(b)?b:null];if(sel[0]===null)sel=[null,null];redraw()}));
$('clearsel').onclick=()=>{sel=[null,null];$('from').value='';$('to').value='';redraw()};
$('add').onclick=()=>{const a=parseFloat($('from').value),b=parseFloat($('to').value),v=parseFloat($('mph').value);
 if(!(isFinite(a)&&isFinite(b)&&b>a&&a>=0&&b<=D.length+1))return status(`Select a stretch: from < to, within 0-${Math.round(D.length)} m.`);
 if(!(isFinite(v)&&v>=0&&v<=40))return status('Max speed must be 0-40 mph.');
 Z.push({from_m:Math.round(a),to_m:Math.round(b),max_mph:v,note:$('note').value});Z.sort((p,q)=>p.from_m-q.from_m);
 sel=[null,null];$('from').value='';$('to').value='';$('note').value='';status('Added. Save to apply it to the planner.');rows();redraw()};
function rows(){$('rows').innerHTML='';Z.forEach((z,i)=>{const tr=document.createElement('tr');
 tr.innerHTML=`<td>${z.from_m}</td><td>${z.to_m}</td><td><input type="number" step="0.5" value="${z.max_mph}"></td><td>${(z.note||'').replace(/</g,'&lt;')}</td><td><button class="del">Delete</button></td>`;
 tr.querySelector('input').oninput=e=>{z.max_mph=parseFloat(e.target.value);redraw()};
 tr.querySelector('button').onclick=()=>{Z.splice(i,1);rows();redraw()};
 tr.onmouseenter=()=>{sel=[z.from_m,z.to_m];redraw()};tr.onmouseleave=()=>{sel=[null,null];redraw()};$('rows').appendChild(tr)});
 if(!Z.length)$('rows').innerHTML='<tr><td colspan="5" style="color:var(--muted)">No zones: the automatic limit applies everywhere.</td></tr>'}
const status=t=>$('status').textContent=t;
$('revert').onclick=()=>{Z=JSON.parse(saved);rows();redraw();status('Reverted to the saved zones.')};
$('save').onclick=async()=>{try{const r=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({zones:Z})});
 const j=await r.json();status(r.ok?`Saved ${j.count} zone(s) to ${j.file}; the planner reloads it within a second.`:`Not saved: ${j.error}`)}catch(e){status('Not saved: '+e)}};
function redraw(){draw();drawProf()}
addEventListener('resize',()=>{fit();drawProf()});rows();fit();drawProf();
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--map', type=Path, default=ROOT / 'maps/local_gps_recording_002')
    parser.add_argument('--port', type=int, default=8091)
    parser.add_argument('--list', action='store_true', help='print the saved zones and exit')
    args = parser.parse_args()
    out = args.map / 'speed_zones.json'
    if args.list:
        route = Route(args.map / 'gps_alignment/trajectory_enu.csv')
        zones = load_speed_zones(out, route.length)
        print(f'{out}: {len(zones)} zone(s), route {route.length:.0f} m')
        for a, b, v in zones:
            print(f'  {a:7.1f} - {b:7.1f} m  ({b - a:5.0f} m)  max {v / MPH:5.2f} mph')
        return
    data = build_data(args.map)
    page = PAGE.replace('__DATA__', json.dumps(data)).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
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
                zones = validate(json.loads(self.rfile.read(int(self.headers['Content-Length'])))['zones'], data['length'])
                doc = {'zones': zones, 'route_length_m': data['length'], 'map': data['map'],
                       'updated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                       'units': 'from_m / to_m: metres along the mapped route (planner s); max_mph: miles per hour',
                       'tool': 'tools/speed_zones.py; read by tools/route_planner.py (reloaded on change)'}
                tmp = out.with_suffix('.json.tmp')
                tmp.write_text(json.dumps(doc, indent=2) + '\n')
                tmp.replace(out)  # atomic: the planner never reads a half-written file
                print(f'Saved {len(zones)} zone(s) to {out}', flush=True)
                self.reply(200, json.dumps({'count': len(zones), 'file': str(out.relative_to(ROOT))}).encode())
            except (ValueError, KeyError, TypeError) as error:
                self.reply(400, json.dumps({'error': str(error)}).encode())

    print(f'Speed zones page: http://127.0.0.1:{args.port}/  (route {data["length"]:.0f} m, {len(data["zones"])} saved '
          f'zone(s)); saves to {out}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
