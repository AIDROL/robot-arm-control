import numpy as np
import pytest

from bench_handoff import check_scene
from overhead_locator import OverheadCalibration
from c02_survey import surveyed_plane, qualify


@pytest.mark.parametrize('marker,z,old', [(1,195.28,207.963),(4,189.33,199.)])
def test_camera_rays_use_surveyed_height_without_moving_target(marker, z, old):
    T = np.diag([1.,-1.,-1.,1.])
    T[:3,3] = [.0,0,1075.]
    camera = OverheadCalibration(np.eye(3),np.zeros(5),(4024,3036),T)
    target = [453.36,-257.61]
    corners = camera.project(np.array([[*target,z]])+np.array([[x,y,0] for x in (-30,30) for y in (-30,30)]))
    row = dict(marker_id=marker,base_z_mm=old,yaw_deg=0.,frames=[
        dict(corners_px=corners.tolist(),yaw_deg=0.,exposure_us=t) for t in (30000,50000,70000)])
    ref = dict(marker_id=marker,base_z_mm=z,yaw_deg=0.,xy_mm=target)
    p = dict(assembly_order=[marker],workflow=dict(scene_match_xy_mm=4.,scene_match_yaw_deg=3.))
    fixed = surveyed_plane(row,camera,z)
    assert check_scene(p,{str(marker):ref},{marker:fixed})[marker]['xy_mm'] < .001
    with pytest.raises(ValueError):
        check_scene(p,{str(marker):ref},{marker:dict(fixed,xy_mm=[458.,-257.61])})
    assert row['base_z_mm'] == old
    with pytest.raises(ValueError):
        surveyed_plane(dict(row,frames=row['frames'][:1]),camera,z)


def test_independent_height_and_pickup_checks():
    assert qualify([195.27,195.28,195.29],195.3,9.,4.,58.9,59.8)==195.28
    for args in [([195.27],195.3,9,4,58,59),([195.,195.],199.,9,4,58,59),
                 ([195.,195.],195.,3,4,58,59),([195.,195.],195.,5,4,60,59),
                 ([195.,195.],195.,5,np.nan,58,59)]:
        with pytest.raises(ValueError):
            qualify(*args)
