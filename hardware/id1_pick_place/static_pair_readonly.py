"""Static camera survey, explicit read-only pose access. No motion authorization."""
from datetime import datetime, timezone
from pathlib import Path
import json, cv2, numpy as np
from time import monotonic
from mzi import config
from arm.safety import controller_lock
from arm.xarm import XArm
from arm.camera import D435
from arm.geometry import rotation_error
from overhead_locator import OverheadCalibration,OverheadMarker,locate_many
from arm.perception import MarkerTracker
from arm.pregrasp import measure_marker

def capture():
    out=Path('logs')/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'-static-pair')
    out.mkdir(mode=0o700)
    print(out,flush=True)
    cfg=config()
    cfg.verify_measured_calibration()
    problem=json.loads(Path('../../configs/probe/mzi.json').read_text())
    cam=D435(cfg.camera.serial,width=cfg.camera.width,height=cfg.camera.height,fps=cfg.camera.fps)
    cal=OverheadCalibration.load(Path('config/site'),8)
    locs=[OverheadMarker(cal,problem['marker_dictionary'],int(i),r['height_above_table_mm']-8,
                         marker_size_mm=r['marker_size_mm']) for i,r in problem['markers'].items()]
    poses=[]
    with controller_lock(cfg.robot_ip):
        arm=XArm.connect(cfg)
        try:
            def check():
                state=arm._call('get_state')
                commands=arm._call('get_cmdnum')
                pose=arm.read_tcp_pose()
                joint=arm.read_joint_angles()
                if state==1 or commands!=0: raise RuntimeError('Not idle')
                if poses and (np.linalg.norm(pose[:3,3]-poses[0][0][:3,3])>.0005 or
                              rotation_error(pose,poses[0][0])>np.deg2rad(.2) or
                              np.max(abs(joint-poses[0][1]))>np.deg2rad(.2)):
                    raise RuntimeError('Pose changed')
                poses.append((pose,joint,state,commands))
            setup=arm.read_controller_setup()
            if (not np.allclose(setup['tcp_offset_mm_rad'],cfg.sdk_tcp_offset_mm_rad,rtol=0,atol=.001)
                    or not np.allclose(setup['world_offset_mm_rad'],0,atol=.001)): raise RuntimeError('frame mismatch')
            check()
            hik=locate_many(locs,0,[70000,50000,100000],out,keep_full=True)
            check()
            t=monotonic()
            cam.start()
            frames=[]
            try:
                for i in range(24):
                    f=cam.capture(cfg.vision.frame_timeout_s)
                    if i>=4: frames.append(f)
                    if i in (3,9,15,21): check()
            finally: cam.stop()
            check()
        finally: arm.disconnect()
    f=frames[-1]
    cv2.imwrite(str(out/'rgb.png'),cv2.cvtColor(f.rgb,cv2.COLOR_RGB2BGR))
    np.savez_compressed(out/'aligned.npz',depth_m=np.array([f.depth_m for f in frames]),rgb=np.array([f.rgb for f in frames]))
    result=dict(poses=[dict(T_base_tcp_m=a.tolist(),joint_rad=b.tolist(),state=c,commands=d) for a,b,c,d in poses],
                T_base_camera_m=(poses[0][0]@cfg.tcp_from_camera).tolist(),K=f.k.tolist(),distortion=list(f.distortion),
                model=f.distortion_model,numbers=[f.number for f in frames],serial=cfg.camera.serial,measurements={})
    detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    ids=set()
    for f in frames:
        corners,found,_=detector.detectMarkers(f.rgb)
        if found is not None:ids.update(map(int,found.flatten()))
    print('Hik',list(hik),'D435',ids,'state',[p[2] for p in poses])
    for i in sorted(ids):
        batches=[]
        for k in range(0,len(frames),5):
            try:
                obs,_=measure_marker(frames[k:k+5],MarkerTracker(cfg.vision.marker_dictionary,'specified_id',i,locked_id=i),
                                     (poses[0][0],t),cfg.tcp_from_camera,cfg.vision)
                batches.append(dict(xyz_mm=(obs.pose[:3,3]*1000).tolist(),yaw_deg=float(np.degrees(obs.yaw_rad)),
                                    pixel=np.asarray(obs.center_px).tolist(),corners=np.asarray(obs.corners_px).tolist()))
            except Exception as e: batches.append(dict(error=str(e)))
        print(i,[r.get('xyz_mm',r.get('error')) for r in batches])
        result['measurements'][i]=batches
    (out/'wrist.json').write_text(json.dumps(result,indent=2,default=float))
if __name__=='__main__': capture()
