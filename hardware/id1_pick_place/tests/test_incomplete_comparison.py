"""No camera, network or robot access. An ack does not mean a goal was reached."""
import json
import numpy as np
import pytest

from mzi_compare import compare_feedback
from arm.sim_joint import SimJointPlanner


@pytest.fixture(autouse=True)
def nominal_model(monkeypatch):
    monkeypatch.setattr("mzi_compare.SimJointPlanner", lambda: SimJointPlanner(calibrated=False))


def compare(folder, events):
    rows = [dict(segment=1, marker=21, phase='observation_move', **e) for e in events]
    (folder/'feedback.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in rows))
    compare_feedback(folder)
    report = json.loads((folder/'joint-comparison.json').read_text())
    assert report['compared'] == 0
    item, = report['strokes']
    assert item['status'] == 'incomplete'
    assert 'actual_s' not in item and 'settled_error_deg' not in item
    return item


def test_stop_before_all_waypoints(tmp_path):
    reference = np.repeat(np.eye(4)[None], 2, axis=0)
    reference[:,0,3] = [.2,.3]
    np.savez(tmp_path/'stroke-0001.npz',t_s=[0.,8.51],reference_m=reference,
             commands_rad=np.zeros((59,7)))
    rows = [dict(event='prepared',t=2.,count=59,speed_scale=.5),
            dict(event='request',t=3.,index=0),dict(event='ack',t=3.001,index=0),
            dict(event='request',t=3.01,index=1),
            dict(event='report',t=3.2,tcp=[201.,0.,0.],state=1,queue=3,error=0,warning=0),
            dict(event='report',t=3.4,tcp=[203.,0.,0.],state=1,queue=3,error=0,warning=0),
            dict(event='report',t=3.6,tcp=[204.,0.,0.],state=4,queue=0,error=0,warning=0),
            dict(event='session_end',t=4.)]
    item = compare(tmp_path,rows)
    assert [item[k] for k in ('planned_commands','requested_commands','acked_commands')] == [59,2,1]
    assert item['speed_scale'] == .5 and item['reference_s'] == 8.51
    assert item['elapsed_to_last_report_s'] == pytest.approx(.6)
    assert item['last_report'] == dict(state=4,queue=0,error=0,warning=0)
    assert item['prior_report']['queue'] == 3
    assert item['target_distance_mm'] == pytest.approx(100.)
    assert item['remaining_mm'] == pytest.approx(96.)
    assert item['progress_fraction'] == pytest.approx(.04)
    assert item['peak_sampled_tcp_mm_s'] == pytest.approx(10.)
    assert item['mean_sampled_tcp_mm_s'] == pytest.approx(7.5)


@pytest.mark.parametrize('reports', [[], [dict(event='report',t=1.1,state=4)],
                                     [dict(event='report',t=1.1,tcp=[0.,0.,0.]),
                                      dict(event='report',t=2.1,tcp=[5.,0.,0.])]])
def test_no_reference_or_insufficient_tcp_samples(tmp_path,reports):
    item = compare(tmp_path,[dict(event='request',t=1.,index=0),*reports])
    assert item['requested_commands'] == 1 and item['acked_commands'] == 0
    assert item['feedback_samples'] == len(reports)
    assert 'remaining_mm' not in item
    assert 'peak_sampled_tcp_mm_s' not in item
    assert 'mean_sampled_tcp_mm_s' not in item
