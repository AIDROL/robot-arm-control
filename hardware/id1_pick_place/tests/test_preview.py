from contextlib import nullcontext
import json
import os
from time import monotonic, sleep, time

import cv2
import numpy as np

from arm.preview import latest_preview, publish


def test_preview_publishes_rgb_for_latest_run_and_cleans_up(tmp_path):
    directory = tmp_path / "001-run" / "preview"
    rgb = np.full((32, 32, 3), (255, 30, 0), dtype=np.uint8)
    file = directory / "d435.jpg"
    with publish(directory, "d435", nullcontext(lambda: rgb), rgb=True, interval=10.):
        deadline = monotonic() + 2.
        while latest_preview(tmp_path, "d435") is None and monotonic() < deadline:
            sleep(.01)
        assert latest_preview(tmp_path, "d435") == file
        np.testing.assert_allclose(cv2.imread(str(file))[0, 0], [0, 30, 255], atol=4)

        old = time() - 5.
        os.utime(file, (old, old))
        assert latest_preview(tmp_path, "d435") is None
        fresh = time()
        os.utime(file, (fresh, fresh))
        (tmp_path / "002-run").mkdir()
        assert latest_preview(tmp_path, "d435") is None

    assert not file.exists()
    report = json.loads((directory / "d435.json").read_text())
    assert report == {"frames_published": 1, "error": None}
