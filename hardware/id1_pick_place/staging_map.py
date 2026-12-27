"""Offline placement sketch. No controller, no write to the hardware problem."""
from pathlib import Path
import sys, json, itertools, copy, math
import numpy as np
import cv2
from arm.m02 import validate_order, pickup_reach_warnings,GAP_MM
from arm.problem import base_radius
from overhead_locator import OverheadCalibration
from mzi_survey import FONTS, NAMES
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.font_manager import FontProperties
from matplotlib import patheffects as pe
from matplotlib.patches import Polygon, Rectangle

p=Path(sys.argv[1])
problem=json.loads(Path('../../configs/probe/mzi.json').read_text())
parts=problem['markers']
ids=(1,4,21,22,5,2)
goal={i:np.array([parts[str(i)]['target'][k] for k in ('x_mm','y_mm')],float) for i in ids}
yaw={i:parts[str(i)]['target']['yaw_deg'] for i in ids}
src={i:goal[i]-[150,0] for i in ids}
obs={i:dict(xy_mm=src[i].tolist(),yaw_deg=yaw[i]) for i in ids}
assert not pickup_reach_warnings(obs)
# Equivalent circumscribed disk, never a measured screen dimension.
proxy=copy.deepcopy(problem)
assert parts['2']['base_size_mm'] is None
proxy['markers']['2']['base_size_mm']=[85*math.sqrt(2)]*2
rad={i:base_radius(i,proxy['markers'][str(i)]) for i in ids}
lo,hi=np.array([problem['workspace_mm'][k] for k in 'xy']).T
edge=min(float(min(*(v-lo-rad[i]),*(hi-v-rad[i]))) for xy in [src,goal] for i,v in xy.items())
assert edge>=0
def segment_check(order):
    validate_order(proxy,obs,list(order))
    occ=src.copy()
    steps=[]
    for i in order:
        a,b=occ[i],goal[i]
        d=b-a
        gaps=[]
        for j,v in occ.items():
            if j==i:continue
            t=float(np.clip((v-a)@d/(d@d),0,1))
            gaps.append((float(np.linalg.norm(v-a-t*d)-rad[i]-rad[j]),j,t))
        gap,other,t=min(gaps)
        if gap<GAP_MM:raise ValueError('sweep')
        steps.append(dict(id=i,closest_id=other,closest_fraction=t,edge_gap_mm=gap))
        occ[i]=b
    return steps
valid=[]
for perm in itertools.permutations(ids):
    try:segment_check(perm)
    except ValueError:continue
    valid.append(perm)
steps=segment_check(ids)
def min_gap(x):
    return min(float(np.linalg.norm(x[i]-x[j])-rad[i]-rad[j]) for i,j in itertools.combinations(ids,2))
report=dict(scope='Manual placement only. No arm, wrist camera, gripper, cabling or 3D collision checks. ID02 provisional 85 mm bounding radius about top tag projection.',
    initial=obs,goals={i:goal[i].tolist() for i in ids},radius_mm=rad,steps=steps,valid_orders=valid,
    min_gap_mm=min_gap(src),final_min_gap_mm=min_gap(goal),minimum_workspace_edge_margin_mm=edge,required_gap_mm=GAP_MM)
print(len(valid),steps,report['min_gap_mm'],report['final_min_gap_mm'],edge)
(p/'staging.json').write_text(json.dumps(report,indent=2))
cal=OverheadCalibration.load(Path('config/site'),8)
photo=cv2.imread(str(p/'hik-100000.png'))
assert photo.shape[1::-1]==cal.image_size
W,H=1400,910
scale=W/photo.shape[1]
ink='#081b2a'; white='#f6fcff'; muted='#b6ccda'; teal='#4effd2';gold='#ffce61'
def color(i):return teal if i in ids[:3] else gold
font=[FontProperties(fname=FONTS/f'NotoSansCJK-{style}.ttc') for style in ('Regular','Bold')]
def proj(xy,z=-8.):
    a=np.atleast_2d(xy)
    return (cal.project(np.c_[a,np.full(len(a),z)])+.5)*scale
def draw(top=False):
    fig=Figure(figsize=(W/100,H/100),dpi=160,facecolor=ink)
    FigureCanvasAgg(fig)
    ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,W),ylim=(H,0));ax.axis('off')
    def label(x,y,s,size=14,c=white,bold=True,align='left',box=None):
        ax.text(x,y,s,fontsize=size,fontproperties=font[int(bold)],va='center',ha=align,color=c,bbox=box,zorder=12)
    def stroke(q,c,lw=1.8,style='-',outline=True):
        v=ax.plot(*np.asarray(q).T,color=c,lw=lw,ls=style,solid_capstyle='round',zorder=7)[0]
        if outline:v.set_path_effects([pe.withStroke(linewidth=lw+2.3,foreground=ink)])
    def rect(x,y,w,h,c,z=4):
        ax.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='none',zorder=z))
    def chip(x,y,s,c,size=13):
        label(x,y,s,size,c,True,'center',dict(boxstyle='round,pad=.22',facecolor=ink,edgecolor=c,lw=1.2))
    title='顶标预期位置与朝向' if top else '六件初始摆位  /  桌面定位'
    label(36,40,title,22)
    label(1360,41,'海康俯视   ·   12:05   /   Base 坐标，单位 mm   /   +X 向左，+Y 向下',14,muted,False,'right')
    y0=79
    crop=round(510/scale)
    ax.imshow(cv2.cvtColor(photo[:crop],cv2.COLOR_BGR2RGB),extent=(0,W,y0+crop*scale,y0),interpolation='antialiased')
    def pix(x,z=-8.):return proj(x,z)+[0,y0]
    def pattern(i,center,size,z=None):
        mat=cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),i,6)
        a=np.radians(yaw[i]);ex=np.array([np.cos(a),np.sin(a)]);ey=np.array([-np.sin(a),np.cos(a)])
        def at(u,v):
            delta=(3-v)*ex*size/6+(3-u)*ey*size/6
            return pix(center+delta,z)[0] if z is not None else center+delta*[-1,1]
        def quad(u,v,m,c,layer):
            q=[at(u,v),at(u+m,v),at(u+m,v+m),at(u,v+m)]
            ax.add_patch(Polygon(q,closed=True,facecolor=c,edgecolor=c,lw=.25,zorder=layer))
        quad(-.25,-.25,6.5,color(i),4)
        quad(0,0,6,ink,5)
        for r,s in np.argwhere(mat>0):quad(s,r,1,color(i),6)
        stroke([at(1.8,-.30),at(4.2,-.30)],white,2.3,'-',False)
    if not top:
        anchors=np.array([[-550,-575],[550,-575],[550,-250],[-550,-250],[-550,-575]])
        bound=np.vstack([np.linspace(a,b,65) for a,b in zip(anchors,anchors[1:])])
        stroke(pix(bound),'#a8d9ff',1.15,(0,(6,5)))
    for i in ids:
        xy=src[i];c=color(i)
        if top:
            z=parts[str(i)]['height_above_table_mm']-8
            pattern(i,xy,60,z)
            center=pix(xy,z)[0]
            chip(*[center[0],center[1]+77],f'ID {i:02d}',c,12)
        else:
            center=pix(xy)[0]
            angle=np.linspace(0,2*np.pi,181)
            q=pix(xy+rad[i]*np.c_[np.cos(angle),np.sin(angle)])
            ax.add_patch(Polygon(q,closed=True,facecolor=c,alpha=.12,edgecolor='none'))
            stroke(q,c,2.3,'--' if i==2 else '-')
            for d in (np.array([15,0]),np.array([0,15])):stroke([center-d,center+d],c,2.7)
            chip(center[0],center[1]+(-37 if i in ids[3:] else 37),f'ID {i:02d}',c,14)
    rect(0,589,W,H-589,ink)
    label(35,620,'彩色图案为顶标朝向示意，按名义高度投影。' if top else '十字对准顶标中心在桌面的垂直投影，圆圈表示底座估算范围。',15)
    label(1365,620,'虚线圆为 02 暂估范围，半径 85 mm' if not top else '白短线表示顶标的正向边',13,muted,False,'right')
    for row,seq in enumerate([ids[3:],ids[:3]]):
        y=692+row*96
        label(39,y,'远排' if row==0 else '近排',17,color(seq[0]))
        for idx,i in enumerate(seq):
            x=133+idx*414
            rect(x,y-41,402,82,'#122e40',2)
            pattern(i,np.array([x+48,y]),49)
            label(x+100,y-15,f'{i:02d}    {NAMES[i]}',15,color(i))
            label(x+100,y+16,f'X {src[i][0]:+.0f}      Y {src[i][1]:.0f}      {yaw[i]:.0f}°',13,white,False)
    label(35,869,'先移走棋盘格、理清线缆。按图案调整朝向，摆好后复拍。',14,muted,False)
    label(1364,869,'后续建议顺序    01 → 04 → 21 → 22 → 05 → 02',14,white,True,'right')
    fig.savefig(p/('tag-guide.png' if top else 'staging.png'),facecolor=ink)
draw()
draw(True)
