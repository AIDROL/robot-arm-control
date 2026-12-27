from observation_feedback import ObservationFeedback
import pytest
from arm.geometry import ArmError

def test_latch_stale_even_after_recovery():
    t=[1.]
    guard=ObservationFeedback(lambda:t[0])
    for t[0] in [1.2,1.4,2.032,2.232]:
        guard.report({})
    with pytest.raises(ArmError, match='ROBOT_REPORT_STALE'):
        guard.verify()

def test_watch_loss_before_next_callback():
    t=[1.]
    guard=ObservationFeedback(lambda:t[0])
    t[0]=1.2
    guard.report({})
    guard.verify()
    t[0]=1.701
    with pytest.raises(ArmError,match='ROBOT_REPORT_STALE'):
        guard.verify()
    t[0]=1.75
    guard.report({})
    with pytest.raises(ArmError,match='ROBOT_REPORT_STALE'):
        guard.verify()

def test_regular_reports():
    t=[1.]
    guard=ObservationFeedback(lambda:t[0])
    for i in range(1,25):
        t[0]=1.+.2*i
        guard.report({})
        guard.verify()
    assert guard.count==24
