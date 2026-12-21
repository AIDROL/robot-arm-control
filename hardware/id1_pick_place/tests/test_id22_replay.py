"""Offline C02 control-flow replay. D435 images, SDK and G2 responses are synthetic."""
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from arm.perception import MarkerTracker
import test_full_bench_cycle as bench


def test_five_parts_recover_from_two_id22_rgbd_dropouts(monkeypatch):
    # 20261216T040737Z overhead (mm, degrees), batch TCP (mm, radians),
    # and 040739Z measured J7. The mock SDK models only J7 independently.
    # Keep the recorded scene independent of logs and the standard bench fixture.
    scan = {21: (-18.36050, -348.90074, 192.27, 48.91001),
            1: (336.51327, -401.59025, 195.28, 67.04765),
            22: (149.09025, -398.74068, 191.70, 98.56767),
            5: (190.59158, 276.14573, 199., 176.42942),
            2: (371.12587, 264.03281, 200.2496, -105.64787)}
    monkeypatch.setattr(bench, 'SCAN', scan)
    monkeypatch.setattr(bench, 'START', [-158.998672, -385.999969, 399.999939,
                                         3.14159231, 0., -1.621586])
    captures, missed, accepted = [], [], []
    fuse = MarkerTracker.fuse_depth

    def record_fusion(self, frames, options, *, settled_at):
        numbers = []
        def record():
            for frame in frames:
                numbers.append(frame.number)
                yield frame
        quality = fuse(self, record(), options, settled_at=settled_at)
        if quality.marker_id == 22:
            accepted.append(numbers)
        return quality

    def connect(cfg, start, *, planning=False):
        arm, camera = bench.connection(cfg, start, planning=planning)
        if planning:
            arm.sdk.j7 = -.128464
        if planning or cfg.vision.marker_id != 22:
            return arm, camera

        close = arm.close_gripper

        def close_after_fusion():
            assert len(missed) == 2
            assert accepted == [captures[-5:]]
            assert len(set(accepted[0])) == 5 and min(accepted[0]) > missed[-1]
            return close()

        def capture(timeout):
            assert arm.sdk.tcp_from_marker is None
            assert arm.sdk.pose[2] == pytest.approx(400., abs=.01)
            frame = camera.capture(timeout)
            captures.append(frame.number)
            if len(captures) in (3, 8):
                # Depth is still plausible. A missing RGB tag invalidates the sample.
                frame.rgb.fill(255)
                missed.append(frame.number)
            return frame

        arm.close_gripper = close_after_fusion
        return arm, SimpleNamespace(capture=capture, capture_rgb=camera.capture_rgb)

    monkeypatch.setattr(MarkerTracker, 'fuse_depth', record_fusion)
    # Also checks pre-close measurement, trial lift, release and empty return to -Y.
    bench.run_five_parts(bench.config_for, connect, expected_order=(21, 1, 2, 5, 22))


def test_five_parts_dim_id22_fuses_before_close(monkeypatch):
    # 20261216T042651Z overhead, TCP at planning and J7 at the start of ID21.
    # Reproduce a normally visible alignment followed by five dim RGB-D frames.
    monkeypatch.setattr(bench, 'SCAN', {
        21: (-19.47308, -362.72071, 192.27, 76.79515),
        1: (349.79988, -418.85624, 195.28, 97.76816),
        22: (150.38504, -397.59997, 191.70, 89.94511),
        5: (242.41371, 288.47508, 199., 88.07693),
        2: (417.23382, 252.95959, 200.2496, -99.60889)})
    monkeypatch.setattr(bench, 'START', [-116.352638, -333.987823, 399.531006,
                                         -3.140422, .002035, -2.351417])
    captured = []
    accepted = []
    fuse = MarkerTracker.fuse_depth

    def record(self, frames, options, *, settled_at):
        quality = fuse(self, frames, options, settled_at=settled_at)
        if quality.marker_id == 22:
            accepted.extend(d.wide_window for d in quality.detections)
        return quality

    def connect(cfg, start, *, planning=False):
        arm, camera = bench.connection(cfg, start, planning=planning)
        if planning:
            arm.sdk.j7 = .620244
        if planning or cfg.vision.marker_id != 22:
            return arm, camera
        close = arm.close_gripper

        def close_after_fusion():
            assert len(set(captured)) == len(captured) == 5
            assert accepted == [True] * 5
            return close()

        def capture(timeout):
            assert arm.sdk.pose[2] == pytest.approx(400., abs=.01)
            frame = camera.capture(timeout)
            captured.append(frame.number)
            rgb = cv2.GaussianBlur(np.where(frame.rgb, 22, 4).astype(np.uint8), (9, 9), 1.8)
            return replace(frame, rgb=rgb)

        arm.close_gripper = close_after_fusion
        return arm, SimpleNamespace(capture=capture, capture_rgb=camera.capture_rgb)

    monkeypatch.setattr(MarkerTracker, 'fuse_depth', record)
    bench.run_five_parts(bench.config_for, connect, expected_order=(21, 1, 2, 5, 22))
