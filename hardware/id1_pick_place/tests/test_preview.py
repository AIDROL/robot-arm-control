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


def test_batch_hik_preview_isolated_and_released_even_after_stop(tmp_path, monkeypatch):
    import subprocess
    from unittest.mock import Mock
    import pytest
    from arm.preview import isolated_hik_preview

    child = Mock()
    child.wait.return_value = 0
    spawn = Mock(return_value=child)
    monkeypatch.setattr(subprocess, 'Popen', spawn)
    with pytest.raises(RuntimeError, match='motion stopped'):
        with isolated_hik_preview(tmp_path, 0, 50000):
            assert spawn.call_args.kwargs['stdin'] == subprocess.PIPE
            assert spawn.call_args.args[0][-3:] == [str(tmp_path), '0', '50000']
            child.stdin.close.assert_not_called()
            raise RuntimeError('motion stopped')
    child.stdin.close.assert_called_once()
    child.wait.assert_called_once()


def test_hik_worker_with_synthetic_source(tmp_path, monkeypatch):
    from pathlib import Path
    import shutil
    from arm import preview

    # Run the real publisher in a private directory without any camera drivers.
    package = tmp_path / 'arm'
    package.mkdir()
    (package / '__init__.py').touch()
    module = package / 'preview.py'
    shutil.copyfile(preview.__file__, module)
    monkeypatch.setattr(preview, '__file__', str(module))
    (tmp_path / 'overhead_locator.py').write_text(
        'from contextlib import nullcontext\n'
        'import numpy as np\n'
        'def hik_preview_source(index, exposure):\n'
        '    assert index == 0 and exposure == 50000\n'
        '    return nullcontext(lambda: np.full((24, 32, 3), 125, dtype=np.uint8))\n')
    directory = tmp_path / '001-run' / 'preview'
    with preview.isolated_hik_preview(directory, 0, 50000):
        deadline = monotonic() + 5.
        while latest_preview(tmp_path, 'hik') is None and monotonic() < deadline:
            sleep(.02)
        assert latest_preview(tmp_path, 'hik') == directory / 'hik.jpg'
    assert latest_preview(tmp_path, 'hik') is None
    assert json.loads((directory / 'hik.json').read_text())['frames_published'] > 0
