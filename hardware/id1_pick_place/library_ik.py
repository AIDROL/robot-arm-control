"""Offline, nominal xArm7 IK screen. No controller or motion interface."""
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from arm.geometry import transform, grasp_pose, release_pose, nominal_observation_pose
from arm.m02 import GAP_MM
from arm.sim_clearance import arm_fixture_gap
from arm.sim_joint import SimJointPlanner, TCP_M

class IK:
    def __init__(self, extension):
        if extension != TCP_M:
            raise ValueError('Nominal bench clearance requires the TCP172 tool')
        self.planner=SimJointPlanner(calibrated=False)
        self.m,self.d=self.planner.model,self.planner.data
        self.origin=self.m.body('link_base').pos.copy()
        self.extension=extension
        self.low,self.high=self.m.jnt_range.T
        self.site=self.m.site('attachment_site').id

    def fk(self,q):
        self.d.qpos[:]=q
        mj.mj_fwdPosition(self.m,self.d)
        rot=self.d.site_xmat[self.site].reshape(3,3)
        tcp=self.d.site_xpos[self.site]+rot[:,2]*self.extension
        return tcp-self.origin,rot

    def solve(self,goal,seed):
        q=seed.copy()
        jp,jr=np.empty((2,3,7))
        for _ in range(95):
            xyz,rot=self.fk(q)
            dx=goal[:3,3]-xyz
            dr=R.from_matrix(goal[:3,:3]@rot.T).as_rotvec()
            if np.linalg.norm(dx)<.00025 and np.linalg.norm(dr)<.0015:
                return q
            mj.mj_jac(self.m,self.d,jp,jr,xyz+self.origin,self.m.body('link7').id)
            j=np.vstack((jp,.25*jr))
            dq=j.T@np.linalg.solve(j@j.T+.00016*np.eye(6),np.r_[dx,.25*dr])
            q=np.clip(q+dq/max(1.,np.max(abs(dq))/.22),self.low+.003,self.high-.003)
        return None

    def follow(self,poses,seed=None):
        bearing=np.arctan2(*poses[0][:2,3][::-1])
        for elbow,roll in [(0.,0.),(.55,0.),(-.55,0.),(0.,-2.8),(0.,2.8)]:
            q=self.m.key('home').qpos.copy()
            q[0]=bearing
            q[2]=elbow
            q[-1]=roll
            if seed is not None:
                if elbow or roll:break
                q=seed.copy()
            qs=[]
            for i,pose in enumerate(poses):
                new=self.solve(pose,q)
                if new is None or (i and np.max(abs(new-q))>.20):break
                if np.minimum(new-self.low,self.high-new).min()<.10:break
                q=new
                qs.append(q)
            else:
                qs=np.array(qs)
                gap,fixture,body=arm_fixture_gap(self.planner,qs,self.planner._fk_rows(qs))
                if gap < GAP_MM:
                    continue
                self.endpoint=poses[-1].copy()
                self.last=qs[-1].copy()
                return dict(samples=len(qs),min_fixture_clearance_mm=gap,nearest_fixture=fixture,
                            nearest_body=body,min_joint_margin_deg=float(np.rad2deg(np.minimum(qs-self.low,self.high-qs).min())),
                            peak_sample_step_deg=float(np.rad2deg(np.abs(np.diff(qs,axis=0)).max())))
        return None

def sample(poses):
    yield poses[0]
    for a,b in zip(poses,poses[1:]):
        dr=R.from_matrix(b[:3,:3]@a[:3,:3].T).as_rotvec()
        n=max(1,int(np.ceil(max(np.linalg.norm(a[:3,3]-b[:3,3])/.015,np.linalg.norm(dr)/.08))))
        for i in range(1,n+1):
            t=i/n
            yield transform(R.from_rotvec(t*dr).as_matrix()@a[:3,:3],(1-t)*a[:3,3]+t*b[:3,3])

def height(a,z):
    b=a.copy()
    b[2,3]=z
    return b

def trial(solver,src,goal,z,part,hand_eye,hw,chain=False):
    marker=transform(R.from_euler('z',src[2],degrees=True).as_matrix(),np.r_[src[:2],z]/1000)
    xy=marker[:2,3]
    obs=nominal_observation_pose(np.eye(4),hand_eye,xy,hw['vision']['observation_distance_mm']/1000)
    off=xy-obs[:2,3]
    heading=np.arctan2(xy[1],xy[0])-np.arctan2(off[1],off[0])
    lift=hw['motion']['transfer_tcp_z_mm']/1000
    for flip in (False,True):
        pick=grasp_pose(marker,np.array(part['grasp']['marker_to_pinch_mm'])/1000,
                        hw['gripper']['tcp_to_pinch_mm']/1000,hw['grasp']['closing_axis_tcp'],
                        np.deg2rad(part['grasp_yaw_adjustment_deg']),flipped=flip)
        place=release_pose(pick,np.linalg.inv(pick)@marker,goal[:2]/1000,np.deg2rad(goal[2]),hw['placement']['z_offset_mm']/1000)
        for angle in (heading,0.,heading+np.pi):
            view=nominal_observation_pose(np.eye(4),hand_eye,xy,hw['vision']['observation_distance_mm']/1000,yaw=angle)
            steps=[view,height(pick,lift),pick,height(pick,pick[2,3]+hw['trial_lift']['height_mm']/1000),
                   height(pick,lift),height(place,lift),place,height(place,place[2,3]+hw['motion']['retreat_clearance_mm']/1000)]
            if chain:
                steps=[solver.endpoint,height(solver.endpoint,lift)]+steps
            result=solver.follow(list(sample(steps)),solver.last if chain else None)
            if result:
                return dict(found=True,flip=flip,view_yaw_deg=float(np.rad2deg(angle)%360),**result)
    return dict(found=False)
