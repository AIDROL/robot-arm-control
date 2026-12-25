"""Exercise the native check-only retry on a synthetic, disconnected bench."""
from functools import partialmethod

import pytest

from arm.geometry import ArmError
from arm.photo_pose import PHOTO_Q, photo_pose
from arm.sim_joint import SimJointPlanner
from test_mzi_autoarm import controller, empty_arm, no_hardware, trace


@pytest.mark.parametrize("second_code", [0, 24])
def test_preview_24_same_parameters_at_most_one_move(monkeypatch, trace, second_code):
    # Use the repository XML only in this SDK double. Leave the deployed
    # planner's mandatory calibration check intact.
    monkeypatch.setattr(SimJointPlanner, "__init__",
                        partialmethod(SimJointPlanner.__init__, calibrated=False))
    arm = empty_arm(False)
    motion = arm.config.motion.model_copy(update={
        "mzi_sim_control": True, "mzi_cruise": True, "mzi_unified": True,
    })
    arm.config = arm.config.model_copy(update={"motion": motion})
    start = photo_pose()
    goal = start.copy()
    goal[2, 3] -= .06
    sdk = controller(arm, start, PHOTO_Q)
    trace.phase = "grasp_clearance"
    previews = []
    original = sdk.set_position

    def reply(*args, **kwargs):
        if "only_check_type" in kwargs:
            assert kwargs["only_check_type"] == 1
            previews.append((args, kwargs.copy()))
            sdk.only_check_result = 24 if len(previews) == 1 else second_code
            if sdk.only_check_result:
                return 1
        else:
            assert len(previews) == 2 and sdk.only_check_result == 0
        return original(*args, **kwargs)

    sdk.set_position = reply

    def descend():
        arm.move_pose(goal, .02, acceleration=.03, monitor=lambda: None)

    if second_code:
        with pytest.raises(ArmError, match="only_check_result=24"):
            descend()
    else:
        descend()
    assert len(previews) == 2 and previews[0] == previews[1]
    assert len(sdk.moves) == int(second_code == 0)
