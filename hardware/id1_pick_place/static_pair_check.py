import cv2,numpy as np,json
from pathlib import Path
from overhead_locator import OverheadCalibration
from scipy.spatial import cKDTree
import sys
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path('logs/20261222T040507904947Z-static-pair')
cal=OverheadCalibration.load(Path('config/site'),8)
w=json.loads((p/'wrist.json').read_text());h=json.loads((p/'overhead.json').read_text())
im=cv2.imread(str(p/'hik-100000.png'));rgb=cv2.imread(str(p/'rgb.png'))
M=np.array(w['T_base_camera_m']);M[:3,3]*=1000;K=np.array(w['K'])
def holes(img,r,contrast):
 g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
 b=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(r*3+1,r*3+1)))
 cs=cv2.findContours(np.uint8(b>contrast)*255,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
 pts=[]
 for c in cs:
  a=cv2.contourArea(c)
  if not 1.25*r*r<a<4.8*r*r or 4*np.pi*a/cv2.arcLength(c,True)**2<.62:continue
  m=cv2.moments(c)
  pts.append([m['m10']/a,m['m01']/a])
 return np.array(pts)

assert np.allclose(w['distortion'],0)
def wrist_plane(q,z):
    rays=np.c_[q,np.ones(len(q))]@np.linalg.inv(K).T@M[:3,:3].T
    return M[:3,3]+rays*((z-M[2,3])/rays[:,2:])
a=h['5'];b=w['measurements']['5']
x=np.median([z['xyz_mm'] for z in b],0)
y=np.median([z['yaw_deg'] for z in b])
hq=np.median([z['corners_px'] for z in a['frames']],0)
u=cal.points_on_plane(hq,x[2]).mean(0)
v=wrist_plane(np.array([z['pixel'] for z in b]),a['base_z_mm']).mean(0)
D=x[:2]-a['xy_mm']
res=dict(hik_ids=list(map(int,h)),wrist_ids=list(map(int,w['measurements'])),tag=5,hik_xyz_mm=a['xy_mm']+[a['base_z_mm']],d435_xyz_mm=x.tolist(),
         d435_minus_hik_mm=[*D,x[2]-a['base_z_mm']],xy_error_mm=np.linalg.norm(D),yaw_error_deg=y-a['yaw_deg'],
         hik_at_wrist_z_mm=u.tolist(),xy_error_same_wrist_z_mm=np.linalg.norm(u-x),
         xy_error_same_nominal_z_mm=np.linalg.norm(v[:2]-a['xy_mm']),wrist_xyz_ptp_mm=np.ptp([z['xyz_mm'] for z in b],0).tolist())
def merge(img,tests,eps):
    q=np.vstack([holes(img,*test) for test in tests])
    tree=cKDTree(q)
    used=set(); pts=[]
    for i,u in enumerate(q):
        if i in used:continue
        ix=tree.query_ball_point(u,eps)
        used.update(ix)
        pts.append(np.median(q[ix],axis=0))
    return np.array(pts)
q=merge(im,[(10,18),(9,40),(10,55),(12,75),(8,28)],10)
r=merge(rgb,[(3,36),(2,25),(3,50)],3)
a1=cal.points_on_plane(q,-8)[:,:2];b1=wrist_plane(r,-8)[:,:2]
d,j=cKDTree(a1).query(b1)
ok=(cKDTree(b1).query(a1)[1][j]==np.arange(len(r)))&(d<12)
# Require each hole on both sides to have at least 2 neighbours at one table pitch.
def grid(x):
    t=cKDTree(x)
    return (t.query_ball_point(x,27,return_length=True)-t.query_ball_point(x,23,return_length=True))>=2
res['mutual_under_12']=int(ok.sum())
ok &= grid(b1)&grid(a1)[j]
diff=b1[ok]-a1[j[ok]]
res['table']=dict(method='Mutual nearest neighbours below 12 mm, >=2 neighbours within 25 +/- 2 mm in each view. Ray-plane z=-8 mm. Periodic grid diagnostic only.',
                 count=int(ok.sum()),median_p90_max_mm=np.percentile(d[ok],[50,90,100]).tolist(),delta_median_mm=np.median(diff,0).tolist())
print(json.dumps(res,indent=1))
res['table']['wrist_uv_hik_uv_delta_xy']=np.c_[r[ok],q[j[ok]],diff].tolist()
depths=np.load(p/'aligned.npz')['depth_m']
zs=[]
for a0,b0 in r[ok]:
    cx,cy=np.rint([a0,b0]).astype(int)
    if cx<9 or cy<9 or cx>630 or cy>470:continue
    yy,xx=np.mgrid[cy-8:cy+9,cx-8:cx+9]
    rr=(yy-b0)**2+(xx-a0)**2
    mask=(rr>=25)&(rr<=64)
    yy,xx=yy[mask],xx[mask]
    depth=depths[:,yy,xx]*1000
    rays=np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(K).T@M[:3,:3].T
    valid=np.isfinite(depth)&(depth>0)
    if valid.mean()<.70:continue
    z=(M[2,3]+rays[None,:,2]*depth)[valid]
    if np.ptp(np.percentile(z,[25,75]))<=6:zs.append(float(np.median(z)))
res['table_depth']=dict(method='D435 depth at 5-8 px annuli, >=70% valid, IQR <=6 mm. Table nominal -8 mm.',
                        count=len(zs),p10_median_p90_z_mm=np.percentile(zs,[10,50,90]).tolist())
(p/'crosscheck.json').write_text(json.dumps(res,indent=2))
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Polygon
from mzi_survey import FONTS
bold=FontProperties(fname=FONTS/'NotoSansCJK-Bold.ttc')
font=FontProperties(fname=FONTS/'NotoSansCJK-Regular.ttc')
fig=Figure(figsize=(13.4,8),dpi=130,facecolor='#081b2a')
FigureCanvasAgg(fig)
def label(xx,yy,s,sz,c='#f3f9fc',b=False):
    fig.text(xx,yy,s,color=c,fontproperties=bold if b else font,fontsize=sz,va='center')
label(.025,.95,'双相机静态核对    /    ID 05   分光器 2',22,b=True)
label(.69,.95,'12:05    ·    7 次 TCP 读数一致',14,'#bed7e5')
label(.025,.88,'海康    3 档曝光    ·    局部视野',14,'#ffce61',True)
label(.51,.88,'D435    20 帧 RGB-D    ·    4 组深度融合',14,'#ffce61',True)
for pos,img,corners,points in [(.025,im,hq,q[j[ok]]),(.51,rgb,np.median([t['corners'] for t in b],0),r[ok])]:
    ax=fig.add_axes([pos,.263,.465,.585]);ax.axis('off')
    ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
    ax.scatter(*points.T,s=11,fc='none',ec='#39ffe2',linewidth=.8)
    ax.add_patch(Polygon(corners,closed=True,lw=2.1,edgecolor='#ffce61',fc='none'))
    ax.scatter(*corners.mean(0),marker='+',s=120,linewidth=2.3,c='#ffce61')
    if pos<.5:ax.set(xlim=(0,2400),ylim=(2100,300))
label(.025,.215,'黄色框为共同顶标     /     青色圈为桌面孔匹配候选     /     单位 mm',13,'#bcd4e3')
label(.025,.148,f"05   平面差 {res['xy_error_mm']:.2f}      偏航差 {res['yaw_error_deg']:.2f}°      海康预设 Z {a['base_z_mm']:.2f}      D435 实测 Z {x[2]:.2f}      同高度复算平面差 {res['xy_error_same_wrist_z_mm']:.2f}",14,b=True)
label(.025,.076,f"桌面   {ok.sum()} 对候选孔    中位差 {np.median(d[ok]):.2f}    P90 {np.percentile(d[ok],90):.2f}       /       {len(zs)} 处孔周深度    Z 中位数 {np.median(zs):.2f}    预设 −8.00",14)
fig.savefig(p/'crosscheck.png',facecolor=fig.get_facecolor())
