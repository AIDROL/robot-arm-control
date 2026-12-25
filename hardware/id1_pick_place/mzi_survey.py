"""Camera-only MZI survey. No controller import or I/O. Coordinates in Base mm."""
from pathlib import Path
import json
from itertools import combinations
from math import dist
import numpy as np
import cv2
from arm.m02 import GAP_MM
from arm.problem import base_radius
from overhead_locator import OverheadCalibration

NAMES = {1:'激光器', 2:'光屏', 4:'分光器 1', 5:'分光器 2', 21:'反射镜 1', 22:'反射镜 2'}
ORDER = (1, 4, 21, 22, 5, 2)
INK, WHITE = '#0b1b29', '#f6fbff'
REAL, GOAL, FAR, ZONE = '#49ffda', '#ffca53', '#edb2ff', '#75c8ff'
FONTS = Path('/usr/share/fonts/opentype/noto')
ROOT = Path(__file__).resolve().parent


def values(t):
    return [t['x_mm'], t['y_mm'], t['yaw_deg']]


def summarize(rows, problem):
    parts = problem['markers']
    g = {i:values(parts[str(i)]['target']) for i in ORDER}
    a = {i:[*rows[i]['xy_mm'], rows[i]['yaw_deg']] for i in ORDER}
    r = {i:base_radius(i, parts[str(i)]) for i in ORDER
         if parts[str(i)].get('base_size_mm') or 'base_radius_mm' in parts[str(i)]}
    def pair(i, j, d):
        return dict(ids=[i, j], distance_mm=d, minimum_mm=r[i]+r[j]+GAP_MM)
    return dict(actual=a, targets=g, far=values(problem['screen_positions']['far']),
                workspace_mm=problem['workspace_mm'], missing_size=sorted(set(a)-set(r)),
                initial_spacing=[pair(i,j,d) for i,j in combinations(r,2)
                                 if (d:=dist(a[i][:2],a[j][:2])) < r[i]+r[j]+GAP_MM],
                occupied_targets=[pair(i,j,d) for i in r for j in r if j!=i
                                  if (d:=dist(g[i][:2],a[j][:2])) < r[i]+r[j]+GAP_MM],
                semantics='Base X, Y in mm and top-tag yaw in degrees. Disk checks only; not a motion plan.')


def render(out, photo, rows, problem, cal, *, historical=False):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.font_manager import FontProperties
    from matplotlib import patheffects as effects
    from matplotlib.patches import Polygon
    bold = FontProperties(fname=FONTS/'NotoSansCJK-Bold.ttc')
    normal = FontProperties(fname=FONTS/'NotoSansCJK-Regular.ttc')
    info = summarize(rows, problem)
    (out/'layout-measurements.json').write_text(json.dumps(info,indent=2,ensure_ascii=False))
    (out/'layout-problem.json').write_text(json.dumps(problem,indent=2,ensure_ascii=False))
    if photo is None or photo.shape[1::-1]!=cal.image_size:
        raise ValueError('布局图需要与标定一致的海康全幅图像')
    # A calibrated plot on the image; map pixel centres through a uniform display scale.
    w = 1400
    h = w * photo.shape[0]/photo.shape[1]
    fig = Figure(figsize=(w/100, (h+85)/100),dpi=155,facecolor=INK)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,w),ylim=(h+85,0))
    ax.axis('off')
    ax.imshow(cv2.cvtColor(photo,cv2.COLOR_BGR2RGB),extent=(0,w,h,0),interpolation='antialiased')
    def project(xy,z):
        v = np.atleast_2d(xy)
        return (cal.project(np.c_[v,np.full(len(v),z)])+.5)*w/photo.shape[1]
    def label(x,y,txt,c=WHITE,sz=12,weight=True,ha='center',box=None,rot=0):
        return ax.text(x,y,txt,color=c,fontsize=sz,fontproperties=bold if weight else normal,
                       va='center',ha=ha,bbox=box,zorder=10,rotation=rot)
    def pill(x,y,txt,c,sz=12):
        label(x,y,txt,c,sz,box=dict(boxstyle='round,pad=.26',facecolor=INK,edgecolor=c,lw=1.0))
    def line(a,b,c,lw=1.6,style='-',layer=4):
        stroke=ax.plot(*np.stack([a,b]).T,color=c,lw=lw,ls=style,zorder=layer,solid_capstyle='round')[0]
        stroke.set_path_effects([effects.withStroke(linewidth=lw+1.6,foreground=INK)])
    def arrow(a,b,c,lw=2.2):
        item=ax.annotate('',xy=b,xytext=a,zorder=6,
                         arrowprops=dict(arrowstyle='-|>',lw=lw,color=c,shrinkA=0,shrinkB=0,mutation_scale=15))
        item.arrow_patch.set_path_effects([effects.withStroke(linewidth=lw+2,foreground=INK)])
    def dot(xy,c,shape='o',size=10):
        ax.plot(*xy,marker=shape,ms=size+2,mec=INK,mew=2,mfc=INK,zorder=7)
        ax.plot(*xy,marker=shape,ms=size,mec=c,mew=2,mfc=INK,zorder=8)
        ax.plot(*xy,marker='o',ms=2.8,mec=c,mfc=c,zorder=9)

    xmin,xmax = info['workspace_mm']['x']
    ymin,ymax = info['workspace_mm']['y']
    table_z = -problem['overhead']['base_mounting_height_mm']
    corners = np.array([[xmax,ymin],[xmin,ymin],[xmin,ymax],[xmax,ymax]])
    border = np.concatenate([np.linspace(a,b,85,endpoint=False) for a,b in zip(corners,np.roll(corners,-1,axis=0))])
    zone = project(border,table_z)
    outline = Polygon(zone,closed=True,fc='none',ec=ZONE,lw=1.9,ls=(0,(5,3)),zorder=2)
    outline.set_path_effects([effects.withStroke(linewidth=3.3,foreground=INK)])
    ax.add_patch(outline)
    for c in project(corners,table_z):
        ax.plot(*c,marker='s',ms=6.5,mec=INK,mfc=ZONE,zorder=3)
    pill(1155,zone[:,1].max()+26,f'工作区   X  {xmin} ～ {xmax}     Y  {ymin} ～ {ymax}  mm',ZONE,11)
    origin=project([0,0],0)[0]
    for coords,txt,clr,offset in [([145,0],'+X','#ff706c',[-28,0]),([0,130],'+Y','#9bff85',[0,24]),
                                  ([-115,0],'−X','#ffaca8',[27,0]),([0,-135],'−Y','#bcffac',[0,-23])]:
        end=project(coords,0)[0]
        if '+' in txt:
            arrow(origin,end,clr,2.9)
        else:
            line(origin,end,clr,1.7,'--')
        pill(*(end+offset),txt,clr,11)
    dot(origin,WHITE,'o',10)
    pill(*(origin+[82,36]),'Base  (0, 0)',WHITE,11)
    # Leader placement preferences are in display units only. Anchors always come from live geometry.
    shifts = {'actual':{1:(80,44),2:(0,-92),4:(-72,-68),5:(0,-77),21:(52,-77),22:(0,-76)},
              'targets':{1:(49,71),2:(0,76),4:(0,-64),5:(106,38),21:(105,37),22:(-54,74)}}
    spots=[]
    for kind,col,marker in [('actual',REAL,'o'),('targets',GOAL,'D'),('far',FAR,'D')]:
        for i in (ORDER if kind!='far' else [2]):
            x,y,yaw=info[kind][i] if kind!='far' else info['far']
            v=np.radians(yaw)
            pt,end=project([[x,y],[x+30*np.cos(v),y+30*np.sin(v)]],rows[i]['base_z_mm'])
            offset=shifts[kind][i] if kind!='far' else (0,76)
            text=f'{i:02d}  {NAMES[i]}'
            if i==2 and kind!='actual':
                text='02  Near' if kind=='targets' else '02  Far'
            spots.append((pt,end,np.array(offset),col,marker,text))
    boxes=[]
    for pt,end,offset,c,marker,txt in spots:
        choices=[offset]+[np.array([np.cos(t),np.sin(t)])*r for r in (80,110,140) for t in np.arange(0,6.28,np.pi/8)]
        def score(pair):
            k,d=pair
            x,y=pt+d
            cost=k
            if x<63 or x>w-63 or y<25 or y>h-25:
                cost+=10000
            for a,b in boxes:
                if abs(x-a)<118 and abs(y-b)<43:
                    cost+=3000
            for other,tip,*_ in spots:
                if any(abs(x-u)<69 and abs(y-v)<29 for u,v in (other,tip)):
                    cost+=1500
            return cost
        delta=min(enumerate(choices),key=score)[1]
        anchor=np.clip(pt+delta,[62,24],[w-62,h-24])
        boxes.append(anchor)
        line(pt,anchor,c,1.15)
        arrow(pt,end,c,2.)
        dot(pt,c,marker,9 if marker=='o' else 8)
        pill(*anchor,txt,c,11)
    y=h+27
    label(25,y,'MZI   /   海康历史回放' if historical else 'MZI   /   海康实拍',WHITE,14,ha='left')
    for x,c,shape,t in [(267,REAL,'o','实测顶标'),(456,GOAL,'D','装配目标'),(650,FAR,'D','光屏远位')]:
        dot((x,y),c,shape,8)
        label(x+21,y,t,c,12,ha='left')
    line([833,y],[875,y],ZONE,1.9,'--')
    label(889,y,'台面工作区',ZONE,12,ha='left')
    label(1375,y,'短箭头表示顶标朝向',WHITE,11,ha='right')
    label(25,h+62,'实测与目标按各器件顶标高度投影，蓝色边界在台面上。受透视影响，请用平面图判断占位。', '#bdcddb',11,False,'left')
    label(1375,h+62,'Base  +Z  朝上，指向相机一侧','#bdcddb',11,False,'right')
    fig.savefig(out/'mzi-layout.png')
    fig.savefig(out/'mzi-layout.jpg',dpi=100,pil_kwargs={'quality':94})
    fig.clear()

    # Same-scale orthographic views. Radii reproduce the planner's conservative base disks.
    from matplotlib.patches import Circle, Rectangle
    fig=Figure(figsize=(13.3,13.4), dpi=128, facecolor='#f4f7fb')
    FigureCanvasAgg(fig)
    def note(x,y,t,sz,color=INK,strong=False,ha='left'):
        fig.text(x,y,t,fontproperties=bold if strong else normal,fontsize=sz,color=color,ha=ha,va='center')
    note(.055,.959,'MZI   /   Base 平面布局',20,strong=True)
    note(.956,.958,'单位  mm     ·     左为 +X，向下为 +Y     ·     箭头表示顶标方向',11,ha='right')
    source_title = '12 月 22 日 12:36 海康历史位置' if historical else '实测位置'
    for kind,top,shade,title in [('actual',.87,'#007d73',source_title),('targets',.341,'#ab5400','装配目标')]:
        note(.055,top+.036,title,13,shade,True)
        note(.951,top+.036,'与海康画面同向   /   等比例俯视',10,'#43617a',ha='right')
        bottom = .43 if kind=='actual' else .065
        ax=fig.add_axes([.063,bottom,.898,top-bottom])
        ax.set_aspect('equal')
        ax.set_xlim(xmax+42,xmin-42)
        span = [v[1] for v in info[kind].values()]
        lower, upper = min(ymin-9,min(span)-85),max(ymax+9,max(span)+85)
        ax.set_ylim(upper,lower)
        ax.set_xticks(np.arange(-500,501,100))
        ax.set_yticks(np.arange(-550,upper,100 if kind=='actual' else 50))
        ax.tick_params(labelsize=9,colors='#526779',length=0,pad=5)
        ax.grid(color='#d7e2e9',lw=.65)
        ax.set_axisbelow(True)
        ax.set_facecolor('#f4f7fb')
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.add_patch(Rectangle((xmin,ymin),xmax-xmin,ymax-ymin,fc='white',ec='#448bc3',lw=1.35,zorder=-2))
        ax.axvline(0,color='#88a5b9',ls=':',lw=1.)
        for i in ORDER:
            x,y,yaw=info[kind][i]
            spec=problem['markers'][str(i)]
            if spec.get('base_size_mm') or 'base_radius_mm' in spec:
                radius=base_radius(i,spec)
                ax.add_patch(Circle((x,y),radius,edgecolor=shade,facecolor=shade+'12',lw=1.1,ls=(0,(4,2))))
            def mark(x,y,yaw,col,name):
                t=np.deg2rad(yaw)
                dx,dy=30*np.cos(t),30*np.sin(t)
                ax.annotate('',xy=(x+dx,y+dy),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',shrinkA=0,shrinkB=0,color=col,lw=1.75,mutation_scale=12))
                ax.plot(x,y,marker='o' if kind=='actual' else 'D',ms=7,mfc=col,mec='white',mew=1.2)
                # Place text opposite the arrow in the vertical direction.
                sign=-1 if dy>10 else 1
                ax.text(x,y+sign*18,name,color=col,va='center',ha='center',fontproperties=bold,fontsize=10)
                ax.text(x,y+sign*36,f'{x:.0f}, {y:.0f}',color='#233c54',va='center',ha='center',fontsize=9)
            mark(x,y,yaw,shade,f'{i:02d}  '+('Near' if i==2 and kind=='targets' else NAMES[i]))
            if kind=='targets' and i==2:
                mark(*info['far'],'#91439e','02  Far')
    screen = problem['markers']['2']
    disk = (f"光屏沿用 M02 半径 {screen['base_radius_mm']:g} mm 的包络。" if 'base_radius_mm' in screen
            else '光屏尺寸待测。' if not screen.get('base_size_mm') else '')
    note(.053,.023,'蓝框为配置工作区。虚线圆估算底座占位，未计线缆。'+disk+'Near 和 Far 共用同一块光屏。',10,'#425a72')
    fig.savefig(out/'mzi-plan-view.png')
    fig.clear()


def replay(directory):
    out = Path(directory)
    problem = json.loads((out/'layout-problem.json').read_text()) if (out/'layout-problem.json').is_file() else json.loads((ROOT.parents[1]/'configs/probe/mzi.json').read_text())
    rows = {int(k):v for k,v in json.loads((out/'overhead.json').read_text()).items()}
    cal = OverheadCalibration.load(ROOT/'config/site',problem['overhead']['base_mounting_height_mm'])
    frame = out/'hik-100000.png'
    if not frame.exists():
        frame=out/'overhead-full.jpg'
    render(out,cv2.imread(str(frame)),rows,problem,cal)


if __name__=='__main__':
    import sys
    replay(sys.argv[1])
