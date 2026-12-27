from io import BytesIO

import pytest

from arm.network_camera import read_part, response_key
from arm.geometry import ArmError


def test_mjpeg_part_metadata_and_exact_payload():
    stream = BytesIO(b'\r\n--frame\r\nContent-Length: 3\r\nX-Frame-Id: 7\r\n'
                     b'X-Timestamp-Ms: 1000\r\n\r\nabc')
    headers, payload = read_part(stream, b'--frame')
    assert response_key(headers) == (7, 1000)
    assert payload == b'abc'


def test_missing_timestamp_rejected():
    with pytest.raises(ArmError):
        response_key({'x-frame-id': '7'})


def test_paired_depth_requires_both_keys_and_discards_pre_barrier(monkeypatch, tmp_path):
    import json
    from time import monotonic

    import cv2
    import numpy as np

    from arm import network_camera as net

    path = tmp_path / 'intrinsics.json'
    path.write_text(json.dumps(dict(image_size=[2, 2], serial='test', model='none',
                                    matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], distortion=[])))
    camera = net.NetworkD435('http://test', path, 'test', (2, 2))
    image = cv2.imencode('.jpg', np.full((2, 2, 3), 120, np.uint8))[1].tobytes()
    depth = cv2.imencode('.png', np.array([[0, 450], [455, 460]], np.uint16))[1].tobytes()
    settled = monotonic() - .5
    camera.frames.extend([((7, 1000), image, monotonic()), ((8, 1100), image, monotonic())])
    monkeypatch.setattr(camera, '_barrier', lambda timeout: (7, 1000))

    class Depth(BytesIO):
        def __init__(self, number, timestamp):
            super().__init__(depth)
            self.headers = {'X-Frame-Id': str(number), 'X-Timestamp-Ms': str(timestamp),
                            'X-Depth-Aligned': 'color', 'X-Depth-Scale': '.001'}

    replies = iter([Depth(7, 1000), Depth(8, 1099), Depth(8, 1100)])
    monkeypatch.setattr(net, 'open_camera', lambda *args, **kwargs: next(replies))
    frame = camera.capture_after(settled, .8)
    assert frame.number == 8 and frame.timestamp_s == 1.1
    assert np.isnan(frame.depth_m[0, 0])
    assert frame.depth_m[0, 1] == pytest.approx(.450)
