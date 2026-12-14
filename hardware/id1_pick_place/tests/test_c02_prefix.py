import numpy as np
import pytest
from unittest.mock import Mock
from arm.geometry import ArmError
from id1_task import preview_candidate


def test_duplicate_rejected_first_leg_does_not_retry_when_only_grasp_changes():
    steps = [('ID 04 observation',np.eye(4),.02,.03),('ID 04 grasp',np.eye(4),.01,.03)]
    error = ArmError('CONTROLLER_PREVIEW_REJECTED','ID 04 observation, sample 2: JOINT_LIMIT')
    error.step_index = 0
    error.__cause__ = ArmError('JOINT_LIMIT')
    arm = Mock()
    arm.preview_cartesian_chain.side_effect = [error, ['ok'], ['ok']]
    cache = {}
    with pytest.raises(ArmError):
        preview_candidate(arm, steps, cache)
    steps[1][1][0,3] = .04
    with pytest.raises(ArmError):
        preview_candidate(arm, steps, cache)
    assert arm.preview_cartesian_chain.call_count == 1
    steps[0][1][0,3] = .0001
    for _ in range(2):
        assert preview_candidate(arm, steps, cache) == ['ok']
    assert arm.preview_cartesian_chain.call_count == 3


def test_speed_error_is_never_reused():
    arm = Mock()
    error = ArmError('CONTROLLER_PREVIEW_REJECTED')
    error.step_index, error.check_result = 0,24
    arm.preview_cartesian_chain.side_effect = [error,['ok']]
    steps = [('ID 04 observation',np.eye(4),.02,.03)]
    cache = {}
    with pytest.raises(ArmError):
        preview_candidate(arm,steps,cache)
    assert preview_candidate(arm,steps,cache)==['ok']
