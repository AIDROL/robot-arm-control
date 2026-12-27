import pytest

import mzi
from arm.problem import scene_inventory


@pytest.mark.parametrize('destination,x', [('near', -115), ('far', -265)])
def test_screen_move_keeps_five_fixed_markers(destination, x):
    original = mzi.read_problem(mzi.PROBLEM)
    job = mzi.single_screen_problem(original, destination)
    assert job['assembly_order'] == [2]
    assert job['markers']['2']['target'] == {'x_mm': x, 'y_mm': -480, 'yaw_deg': 0}
    assert set(scene_inventory(job)) == mzi.IDS
    for fixed in job['fixed_markers']:
        target = original['markers'][str(fixed['marker_id'])]['target']
        assert fixed['xy_mm'] == [target['x_mm'], target['y_mm']]
        assert fixed['yaw_deg'] == target['yaw_deg']
    assert original['markers']['2']['target']['x_mm'] == -115


def test_screen_pose_wraps_yaw_and_rejects_wrong_position():
    workflow = {'scene_match_xy_mm': 4., 'scene_match_yaw_deg': 3.}
    target = {'x_mm': -115, 'y_mm': -480, 'yaw_deg': 0}
    assert mzi.inside({'xy_mm': [-115, -481], 'yaw_deg': 359}, target, workflow)
    assert not mzi.inside({'xy_mm': [-265, -480], 'yaw_deg': 0}, target, workflow)
