"""Offline checks only. No controller / camera sessions."""
import numpy as np
import pytest
import mzi_speed_study as study
from arm.xarm import XArm


@pytest.mark.parametrize("fraction", [.06, .10, .16, .24, .34, .45, .5])
def test_ramps(fraction):
    u = np.linspace(0., 1., 10001)
    s,v,a = study.cruise(u, fraction)
    assert np.all(np.diff(s) > 0.)
    np.testing.assert_allclose(s[[0,-1]], [0,1])
    np.testing.assert_allclose(v[[0,-1]], 0.)
    np.testing.assert_allclose(a[[0,-1]], 0.)
    np.testing.assert_allclose(np.gradient(s, u), v, atol=4.e-6)
    np.testing.assert_allclose(np.gradient(v, u), a, atol=.1)


def test_study_keeps_original_limits_and_endpoints(monkeypatch):
    def forbid(*args,**kwargs):
        pytest.fail("No hardware connection in timing study")
    monkeypatch.setattr(XArm, "connect", forbid)
    original = study.compare_ramps
    def check(model, line, motion):
        alt = original(model, line, motion)
        assert alt.metrics["hardware_authorized"] is False
        np.testing.assert_array_equal(alt.q_rad[[0,-1]], line.q_rad[[0,-1]])
        np.testing.assert_allclose(alt.tcp_m[[0,-1]],line.tcp_m[[0,-1]],atol=1e-9)
        assert alt.t_s[-1] <= line.t_s[-1]
        np.testing.assert_allclose(np.diff(alt.t_s),.01,atol=1e-10)
        v = np.diff(alt.q_rad, axis=0)*100
        a = np.diff(v,axis=0)*100
        assert abs(v).max() <= motion.max_joint_speed_rad_s+1.e-8
        assert abs(a).max() <= motion.joint_acceleration_rad_s2+1.e-8
        v = np.diff(alt.tcp_m[:,:3,3],axis=0)*100
        a = np.diff(v,axis=0)*100
        assert np.linalg.norm(v,axis=1).max() <= line.metrics["speed_m_s"]+1.e-8
        assert np.linalg.norm(a,axis=1).max() <= line.metrics["acceleration_m_s2"]+1.e-8
        return alt
    monkeypatch.setattr(study, "compare_ramps", check)
    report = study.run()
    assert report['hardware_authorized'] is False
    assert len(report['strokes']) == 74
    assert report['summary']['original_s'] == pytest.approx(888.09,abs=.01)
    assert report['summary']['cruise_original_limits_s'] < report['summary']['original_s']
