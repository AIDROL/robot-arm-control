"""Self-contained, device-free playback of the nominal native-motion plan."""
import json
from pathlib import Path

import numpy as np

from arm.problem import scene_inventory


def render(out: Path, traces, scan, problem):
    """Export XY, height and joint-7 samples. Playback never opens a device."""
    seen = {int(i): v for i, v in scan.items()}
    parts = {}
    for i, spec in scene_inventory(problem).items():
        row, target = seen[i], spec.get('target')
        parts[i] = dict(id=i, start=[*row['xy_mm'], row['yaw_deg']],
                        target=([target['x_mm'], target['y_mm'], target['yaw_deg']]
                                if target else None))

    lines = []
    elapsed = 0.
    grasp = None
    for marker_id, stage, line in traces:
        i = int(marker_id or 0)
        t = np.asarray(line.t_s, float)
        if len(t) < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
            raise ValueError('Invalid playback times')
        # Display at ~25 Hz, retaining every stroke endpoint. This has no
        # effect on either the planner's sampling or the command stream.
        step = max(1, round(.04 / (t[-1] - t[0]) * (len(t) - 1)))
        idx = np.unique(np.r_[np.arange(0, len(t), step), len(t) - 1])
        tcp = np.asarray(line.tcp_m)[idx]
        ts = elapsed + t[idx] - t[0]
        values = np.column_stack((ts, tcp[:, :3, 3] * 1000., np.rad2deg(line.q_rad[idx, 6])))
        if i in parts:
            parts[i].setdefault('begin', elapsed)
        if stage == 'trial_lift' and grasp is None:
            # Keep the measured tag-to-tool transform throughout a loaded
            # stroke. Tool yaw can differ from tag yaw by a symmetric flip.
            x, y, yaw = parts[i]['start']
            a = np.deg2rad(yaw)
            tag = np.eye(4)
            tag[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
            tag[:3, 3] = np.array([x, y, seen[i]['base_z_mm']]) / 1000.
            grasp = i, np.linalg.solve(tcp[0], tag)
            parts[i]['pick'] = elapsed
        if grasp is not None:
            if i != grasp[0]:
                raise ValueError('Playback marker changed before release')
            tag = tcp @ grasp[1]
            yaw = np.rad2deg(np.unwrap(np.arctan2(tag[:, 1, 0], tag[:, 0, 0])))
            values = np.column_stack((values, tag[:, :2, 3] * 1000., yaw))
            if stage == 'release_height':
                parts[i].update(drop=float(ts[-1]), end=values[-1, 5:].tolist())
                grasp = None
        lines.append(dict(id=i, stage=stage, kind=line.metrics['native'],
                          begin=elapsed, end=float(ts[-1]), pts=values.round(6).tolist()))
        elapsed = float(ts[-1])
    if not lines or grasp is not None:
        raise ValueError('Incomplete motion plan')
    data = json.dumps(dict(lines=lines, parts=list(parts.values())), allow_nan=False,
                      separators=(',', ':')).replace('<', r'\u003c')
    path = Path(out) / 'playback.html'
    path.write_text(_HTML.replace('__PLAN__', data), encoding='utf-8')
    return path


_HTML = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>MZI · 搬运轨迹回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f0f4f6;color:#152e42;font:14px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:auto;padding:20px}header,.flex,.tools,.item{display:flex;align-items:center;justify-content:space-between;gap:10px}
h1{font-size:23px;margin:0 0 4px}p{margin:0;color:#52697b}b,strong{font-weight:650}
section{margin-top:14px;background:white;border:1px solid #dae3e9;border-radius:12px;overflow:hidden}
article{display:grid;grid-template-columns:minmax(0,1fr) 265px}aside{padding:18px;border-left:1px solid #dfe7eb}
.map{padding:14px 18px 4px;min-width:0;background:#fcfdfe}canvas{display:block;width:100%;height:auto}
.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:#52697b}.legend b{margin-right:4px}
.native{color:#1b60ab}.line{color:#008176}.active{color:#c35312}
#step{font-size:19px;margin:5px 0 0}#stage{min-height:24px;color:#536a7b}
.readout{display:grid;grid-template-columns:1fr 1fr;gap:8px;padding:14px 0;margin:12px 0;border-block:1px solid #dfe7eb}
.readout div{font-size:12px;color:#567}.readout b{display:block;color:#152e42;font:600 17px/1.5 ui-monospace,monospace}
.item{width:100%;margin-top:5px;border:0;border-radius:5px;background:#f2f6f8;padding:7px 9px;font-size:13px;line-height:1.5}
.item[aria-current=true]{background:#ffeedc;color:#a64812}.item.done{color:#007362;background:#e4f5ef}
.item:disabled{opacity:.75;cursor:default}.note{font-size:12px;line-height:1.65;color:#577080;margin-top:12px}
footer{padding:10px 18px 16px;border-top:1px solid #dfe7eb}.tools{justify-content:flex-start;flex-wrap:wrap}
button,select{font:inherit;background:white;color:inherit;cursor:pointer;border:1px solid #cbd8e0;border-radius:7px;padding:6px 12px}
button:hover:enabled,select:hover{border-color:#2565a7;background:#e3effa}#play{background:#17599a;color:white;min-width:84px}
#clock{margin-left:auto;font:600 14px ui-monospace,monospace}input{accent-color:#195da0}#seek{width:100%;margin:4px 0 12px;cursor:pointer}
#height{height:70px;cursor:crosshair}label{display:flex;align-items:center;gap:4px;cursor:pointer}.kicker{color:#28638b;font-weight:650;letter-spacing:.5px}
@media(max-width:850px){main{padding:10px}article{display:block}aside{border:0;border-top:1px solid #dfe7eb;padding:10px 14px}
.readout{grid-template-columns:repeat(4,minmax(0,1fr));padding:6px 0;margin:6px 0}.readout b{font-size:15px}#list{display:grid;grid-template-columns:1fr 1fr;gap:4px}
.item{margin:0;padding:6px;font-size:12px}.map,footer{padding:9px}header,.map .flex{flex-wrap:wrap}.tools{gap:5px}button,select{padding:5px 7px}#clock{font-size:12px}}
</style>
<main>
<header><div><h1>MZI 搬运轨迹回放</h1><p>离线运动学模型 · 无实机反馈或相机画面</p></div>
<label><input type="checkbox" id="all" checked> 显示全部轨迹</label></header>
<section><article>
<div class="map">
<div class="flex"><strong>Base XY 俯视图 · mm</strong><div class="legend">
<span><b class="native">━</b>MoveJ</span><span><b class="line">━</b>MoveL</span>
<span><b class="active">◎</b>TCP</span><span>┄ 目标</span></div></div>
<canvas id="xy" width="1220" height="840" aria-label="机械臂 TCP 轨迹和器件位置"></canvas>
</div>
<aside><div class="kicker" id="counter"></div><h2 id="step"></h2><div id="stage"></div>
<div class="readout"><div>X / mm<b id="x"></b></div><div>Y / mm<b id="y"></b></div>
<div>TCP Z / mm<b id="z"></b></div><div>J7 / °<b id="wrist"></b></div></div>
<div class="flex"><strong>器件状态</strong><span id="progress"></span></div><div id="list"></div>
<p class="note">点击器件跳至该件起点。箭头表示顶标 +X 方向。图标仅示意中心和朝向，不代表底座外形或净空。</p>
</aside></article>
<footer><div class="flex"><strong>TCP 高度 · mm</strong><span id="timeline"></span></div>
<canvas id="height" aria-label="参考时间与 TCP 高度"></canvas>
<input id="seek" type="range" min="0" value="0" step="any" aria-label="运动时间">
<div class="tools"><button id="play">播放</button><button id="prev">上一段</button><button id="next">下一段</button>
<select id="rate" aria-label="回放倍率"><option value="0.5">0.5×</option><option value="1" selected>1×</option>
<option value="2">2×</option><option value="4">4×</option><option value="8">8×</option><option value="16">16×</option></select>
<span id="clock"></span></div></footer>
</section><p class="note">时间轴只累计规划运动时长，未计入取像、运算、夹爪开合和等待。试提至释放期间假设器件与夹爪刚性连接。位姿、抓取和放置均待实机验证。</p>
</main>
<script>
'use strict';
const {lines,parts}=__PLAN__;
const $=id=>document.getElementById(id), fmt=i=>String(i).padStart(2,'0');
const stages={entry:'进入拍照位',observation:'前往观察位',observation_move:'前往观察位',
 pregrasp_transfer:'移至抓取上方',pregrasp_rotation:'调整夹爪朝向',grasp_clearance:'接近器件',
 grasp_approach:'下降至夹持面',trial_lift:'试提',lift:'提至搬运高度',transfer:'搬运至目标上方',
 rotate_at_transfer_height:'高位调整朝向',lower:'下降至放置区',release_height:'降至释放高度',
 retreat:'松爪后撤离',park:'返回拍照位'};
const names={1:'激光器',2:'光屏',4:'分光镜',5:'分光镜',21:'反射镜',22:'反射镜'};
const total=lines.at(-1).end, order=parts.filter(p=>p.pick!=null).sort((a,b)=>a.pick-b.pick);
const sorted=order.concat(parts.filter(p=>p.pick==null));
const color=l=>l.kind==='MoveJ'?'#256bbb':'#008376';
const clock=t=>fmt(Math.floor(t/60))+':'+fmt(Math.floor(t%60))+'.'+Math.floor(t*10)%10;
let now=0, idx=0, playing=false, last=0, frame;
const buttons=new Map();
for(const p of sorted){
 const b=document.createElement('button'), title=document.createElement('b'), status=document.createElement('span');
 title.textContent=fmt(p.id)+'  '+(names[p.id]||'器件'); b.className='item'; b.append(title,status);
 b.disabled=p.pick==null; b.onclick=()=>seek(p.begin); $('list').append(b); buttons.set(p.id,b);
}
const xy=$('xy'), g=xy.getContext('2d'), height=$('height'), h=height.getContext('2d');
const W=xy.width,H=xy.height, xyPoint=(x,y)=>[W/2-x, H-170+y];
// Base +X points to the left, +Y down, with identical scales on both axes.
function line(c,x0,y0,x1,y1,stroke,w=1){
 c.beginPath();c.moveTo(x0,y0);c.lineTo(x1,y1);c.lineWidth=w;c.strokeStyle=stroke;c.stroke();
}
function ring(x,y,r,stroke,fill,width=2){
 g.beginPath();g.arc(x,y,r,0,Math.PI*2);if(fill){g.fillStyle=fill;g.fill()}
 g.lineWidth=width;g.strokeStyle=stroke;g.stroke();
}
function label(x,y,text,c,size=18){
 g.fillStyle=c;g.textAlign='center';g.textBaseline='middle';g.font='600 '+size+'px system-ui,sans-serif';g.fillText(text,x,y);
}
function part(p,position,status){
 const [x,y]=xyPoint(...position), a=position[2]*Math.PI/180, target=status==='target';
 const color=target?'#687b8e':status==='held'?'#c35312':status==='done'?'#007260':'#254562';
 if(target)g.setLineDash([6,5]);ring(x,y,target?35:26,color,target?null:'#fff',target?2:3);g.setLineDash([]);
 g.save();g.translate(x,y);g.rotate(-a);g.fillStyle=color;g.beginPath();
 const r=target?38:29;g.moveTo(-r-13,0);g.lineTo(-r,8);g.lineTo(-r,-8);g.closePath();g.fill();g.restore();
 label(x,target?y-50:y,fmt(p.id),color,target?18:23);
}
function sample(l){
 const pts=l.pts; let a=0,b=pts.length-1;
 while(b-a>1){let m=(a+b)>>1;if(pts[m][0]<=now)a=m;else b=m}
 const v=pts[a],w=pts[b],r=Math.max(0,Math.min(1,(now-v[0])/(w[0]-v[0]||1)));
 return v.map((x,j)=>x+r*(w[j]-x));
}
function board(l,v){
 g.clearRect(0,0,W,H);
 for(let x=-500;x<=500;x+=100){
  let [a]=xyPoint(x,0);line(g,a,35,a,H-30,x?'#dfe8ee':'#b2c6d3',x?1:2);label(a,16,x,'#627c91',16);
 }
 for(let y=-600;y<=100;y+=100){
  const b=xyPoint(0,y)[1];line(g,75,b,W-75,b,y?'#dfe8ee':'#b2c6d3',y?1:2);label(39,b,y,'#627c91',16);
 }
 const [ax,ay]=xyPoint(0,0);ring(ax,ay,31,'#abc2d1','#ecf2f6');label(ax,ay,'Base','#466880',18);
 label(ax-94,ay-17,'← +X','#49687c');label(ax+43,ay+84,'+Y ↓','#49687c');
 for(const s of lines){
  if(s!==l&&!$('all').checked)continue;
  g.beginPath();g.lineWidth=s===l?6:3;g.strokeStyle=color(s);g.globalAlpha=s===l?1:.44;
  for(const q of s.pts)g.lineTo(...xyPoint(q[1],q[2]));g.stroke();
 }
 g.globalAlpha=1;
 for(const p of parts)if(p.target&&now<p.drop)part(p,p.target,'target');
 for(const p of parts){
  const b=buttons.get(p.id),done=now>=p.drop,held=now>=p.pick&&!done,active=p.id===l.id&&!done;
  b.setAttribute('aria-current',String(active));b.classList.toggle('done',done);
  b.lastChild.textContent=done?'已放置':held?'夹持中':p.pick==null?'原位保留':active?'接近中':'待搬运';
  part(p,done?p.end:held?v.slice(5):p.start,done?'done':held?'held':'start');
 }
 const [x,y]=xyPoint(v[1],v[2]);ring(x,y,33,'#dc630c',null,4);
 for(const sign of [-1,1]){line(g,x+sign*24,y,x+sign*45,y,'#dc630c',4);line(g,x,y+sign*24,x,y+sign*45,'#dc630c',4)}
}
function chart(v){
 const w=height.width, right=w-5, X=t=>5+(right-5)*t/total,Y=z=>127-z*.265;
 h.clearRect(0,0,w,140);
 for(const z of [100,200,300,400])line(h,5,Y(z),right,Y(z),'#e5ecf1',2);
 for(const l of lines){
  h.beginPath();h.strokeStyle=color(l);h.lineWidth=3;
  for(const p of l.pts)h.lineTo(X(p[0]),Y(p[3]));h.stroke();
 }
 for(const p of order){
  const x=X(p.begin);line(h,x,14,x,126,'#cad6df',2);h.fillStyle='#405d73';h.font='bold 21px system-ui';h.fillText(fmt(p.id),x+5,134);
 }
 line(h,X(now),4,X(now),137,'#c35312',3);h.beginPath();h.arc(X(now),Y(v[3]),6,0,Math.PI*2);h.fillStyle='#c35312';h.fill();
}
function draw(){
 idx=lines.findIndex(l=>l.end>now);if(idx<0)idx=lines.length-1;
 const l=lines[idx],v=sample(l);board(l,v);chart(v);
 $('counter').textContent='第 '+(idx+1)+' / '+lines.length+' 段 · '+l.kind;
 $('step').textContent=now>=total?'回放结束':(l.id&&l.stage!=='park'?'ID '+fmt(l.id)+' · ':'')+(stages[l.stage]||l.stage);
 $('stage').textContent=l.begin.toFixed(1)+' – '+l.end.toFixed(1)+' s';
 ['x','y','z','wrist'].forEach((k,i)=>$(k).textContent=v[i+1].toFixed(1));
 $('progress').textContent=order.filter(p=>p.drop<=now).length+' / '+order.length+' 已放置';
 $('timeline').textContent='参考运动时间 '+total.toFixed(1)+' s';
 $('clock').textContent=clock(now)+' / '+clock(total);$('seek').value=now;
 $('play').textContent=playing?'暂停':now>=total?'重播':'播放';
}
function seek(t){now=Math.max(0,Math.min(total,t));last=performance.now();draw()}
function tick(t){
 if(!playing)return;
 now=Math.min(total,now+Math.max(0,t-last)/1000*Number($('rate').value));last=t;
 if(now>=total)playing=false;else frame=requestAnimationFrame(tick);draw();
}
$('play').onclick=()=>{
 playing=!playing; cancelAnimationFrame(frame); if(now>=total)now=0;
 if(playing){last=performance.now();frame=requestAnimationFrame(tick)}draw();
};
$('prev').onclick=()=>seek(lines[Math.max(0,idx-1)].begin);
$('next').onclick=()=>seek(lines[idx+1]?.begin??total);
$('seek').max=total;$('seek').oninput=e=>seek(Number(e.target.value));$('all').onchange=draw;
height.onclick=e=>seek(total*(e.offsetX*2-5)/(height.width-10));
function resize(){height.width=height.clientWidth*2;height.height=140;draw()}
window.addEventListener('resize',resize);resize();
</script>
</html>"""
