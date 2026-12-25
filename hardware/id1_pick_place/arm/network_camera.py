"""Read-only HTTP camera adapters for the MZI bench."""
from collections import deque
from email.utils import parsedate_to_datetime
import json
from os import environ
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic
from urllib.request import ProxyHandler, build_opener

import cv2
import numpy as np

from .geometry import ArmError


def open_camera(url, timeout=2.):
    return build_opener(ProxyHandler({})).open(url, timeout=timeout)


def read_part(stream, boundary):
    line = stream.readline(256).strip()
    if not line:
        line = stream.readline(256).strip()
    if line != boundary:
        raise ArmError('CAMERA_PROTOCOL', 'Invalid MJPEG boundary')
    headers = {}
    for _ in range(24):
        line = stream.readline(1024).strip()
        if not line:
            break
        name, sep, value = line.partition(b':')
        if not sep:
            raise ArmError('CAMERA_PROTOCOL', 'Invalid MJPEG header')
        headers[name.decode('ascii').lower()] = value.decode('ascii').strip()
    else:
        raise ArmError('CAMERA_PROTOCOL', 'Too many MJPEG headers')
    try:
        length = int(headers['content-length'])
        if not 0 < length <= 8_000_000:
            raise ValueError(length)
    except (KeyError, ValueError) as error:
        raise ArmError('CAMERA_PROTOCOL', 'Invalid frame length') from error
    payload = stream.read(length)
    if len(payload) != length:
        raise ArmError('CAMERA_DISCONNECTED', 'Incomplete MJPEG frame')
    return headers, payload


def response_key(headers):
    try:
        key = int(headers['x-frame-id']), int(headers['x-timestamp-ms'])
        if min(key) < 0:
            raise ValueError(key)
        return key
    except (KeyError, ValueError) as error:
        raise ArmError('CAMERA_PROTOCOL', 'Missing or invalid frame metadata') from error


def jpeg(payload, size=None):
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None or (size is not None and image.shape[1::-1] != size):
        raise ArmError('CAMERA_PROTOCOL', 'Unexpected RGB image size')
    return image


def stream_boundary(response):
    value = response.headers.get_param('boundary')
    if response.headers.get_content_type() != 'multipart/x-mixed-replace' or not value:
        raise ArmError('CAMERA_PROTOCOL', 'Expected multipart MJPEG')
    return b'--' + value.encode('ascii')


class NetworkD435:
    def __init__(self, url, intrinsics, serial, size):
        self.url = url.rstrip('/')
        data = json.loads(Path(intrinsics).read_text())
        self.size = tuple(size)
        if tuple(data['image_size']) != self.size or str(data['serial']) != str(serial):
            raise ArmError('INVALID_INTRINSICS', 'D435 serial or stream size differs')
        self.intrinsics = (np.asarray(data['matrix'], dtype=float), tuple(data['distortion']),
                           data['model'].rsplit('.', 1)[-1])
        from .perception import rays
        from .camera import RGBFrame
        rays(RGBFrame(None, *self.intrinsics, 0, 0., 0.), np.array([[0., 0.]]))
        self.frames = deque(maxlen=60)
        self.changed = Condition()
        self.closed = Event()
        self.thread = None
        self.failure = None
        self.last = (-1, -1)

    def start(self, *, rgb_only=False):
        if self.thread is not None:
            raise ArmError('CAMERA_PROTOCOL', 'Camera already started')
        self.closed.clear()
        self.frames.clear()
        self.failure = None
        self.last = (-1, -1)
        self._settled_at = None
        self.thread = Thread(target=self._receive, daemon=True)
        self.thread.start()

    def stop(self):
        self.closed.set()
        if self.thread:
            self.thread.join(2.5)
            if self.thread.is_alive():
                raise ArmError('CAMERA_TIMEOUT', 'RGB receiver did not stop')
            self.thread = None

    def _receive(self):
        try:
            with open_camera(self.url + '/video') as stream:
                boundary = stream_boundary(stream)
                read_part(stream, boundary)
                previous = (-1, -1)
                while not self.closed.is_set():
                    headers, payload = read_part(stream, boundary)
                    key = response_key(headers)
                    if key[0] <= previous[0] or key[1] <= previous[1]:
                        raise ArmError('STALE_FRAME', 'RGB sequence reset or repeated')
                    previous = key
                    with self.changed:
                        self.frames.append((key, payload, monotonic()))
                        self.changed.notify_all()
        except Exception as error:
            with self.changed:
                self.failure = error
                self.changed.notify_all()

    def _wait(self, select, deadline):
        with self.changed:
            while True:
                if self.failure:
                    raise ArmError('CAMERA_DISCONNECTED', str(self.failure))
                entry = select(self.frames)
                if entry is not None:
                    return entry
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise ArmError('CAMERA_TIMEOUT')
                self.changed.wait(remaining)

    def _barrier(self, timeout):
        # Date and frame timestamps come from the same service clock. Advancing
        # past the entire HTTP Date second avoids trusting local wall-clock skew.
        with open_camera(self.url + '/status', timeout=timeout) as response:
            server_ms = int(parsedate_to_datetime(response.headers['Date']).timestamp() * 1000)
            frame_id = int(json.load(response)['frame_id'])
        return frame_id, server_ms + 999

    def _capture(self, timeout, *, depth, settled_at=None):
        from .camera import Frame, RGBFrame
        deadline = monotonic() + timeout
        try:
            barrier = self._barrier(timeout) if settled_at is not None else self.last
            minimum = tuple(max(a, b) for a, b in zip(barrier, self.last))

            def is_new(entry):
                return (entry[0][0] > minimum[0] and entry[0][1] > minimum[1]
                        and (settled_at is None or entry[2] > settled_at))

            while True:
                self._wait(lambda frames: next((v for v in reversed(frames) if is_new(v)), None),
                           deadline)
                if not depth:
                    key, payload, received = self._wait(
                        lambda frames: next((v for v in reversed(frames) if is_new(v)), None), deadline)
                    frame = RGBFrame(cv2.cvtColor(jpeg(payload, self.size), cv2.COLOR_BGR2RGB),
                                     *self.intrinsics, key[0], key[1] / 1000, received)
                    break
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise ArmError('CAMERA_TIMEOUT')
                with open_camera(self.url + '/depth.png', timeout=remaining) as response:
                    headers = {k.lower(): v for k, v in response.headers.items()}
                    key = response_key(headers)
                    if key[0] <= minimum[0] or key[1] <= minimum[1]:
                        self.closed.wait(.025)
                        continue
                    scale = float(headers['x-depth-scale'])
                    if headers.get('x-depth-aligned') != 'color' or not np.isfinite(scale) or scale <= 0:
                        raise ArmError('CAMERA_PROTOCOL', 'Invalid depth alignment or scale')
                    raw = response.read(2_000_001)
                if len(raw) > 2_000_000 or not raw.startswith(b'\x89PNG\r\n\x1a\n'):
                    raise ArmError('CAMERA_PROTOCOL', 'Expected bounded depth PNG')
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
                if image is None or image.dtype != np.uint16 or image.shape != self.size[::-1]:
                    raise ArmError('CAMERA_PROTOCOL', 'Expected color-aligned Z16 depth')
                try:
                    _, payload, received = self._wait(
                        lambda frames: next((v for v in frames if v[0] == key and is_new(v)), None),
                        min(deadline, monotonic() + .15))
                except ArmError as error:
                    if error.code != 'CAMERA_TIMEOUT':
                        raise
                    continue
                depth_m = image.astype(np.float32) * scale
                depth_m[image == 0] = np.nan
                frame = Frame(cv2.cvtColor(jpeg(payload, self.size), cv2.COLOR_BGR2RGB),
                              depth_m, *self.intrinsics, key[0], key[1] / 1000, received)
                break
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ArmError('CAMERA_DISCONNECTED', str(error)) from error
        self.last = key
        return frame

    def capture(self, timeout=2.):
        return self._capture(timeout, depth=True)

    def capture_rgb(self, timeout=2.):
        return self._capture(timeout, depth=False)

    def capture_after(self, settled_at, timeout, *, rgb_only=False):
        # Reuse a post-settle barrier across successive captures at the same stop.
        if getattr(self, '_settled_at', None) == settled_at and self.last[0] >= 0:
            return self._capture(timeout, depth=not rgb_only)
        frame = self._capture(timeout, depth=not rgb_only, settled_at=settled_at)
        self._settled_at = settled_at
        return frame

    def preview_rgb(self):
        with self.changed:
            entry = self.frames[-1] if self.frames else None
        return None if entry is None else cv2.cvtColor(jpeg(entry[1], self.size), cv2.COLOR_BGR2RGB)


def configured_d435(serial, *, width, height, fps):
    from .camera import D435
    if url := environ.get('MZI_D435_URL'):
        return NetworkD435(url, environ['MZI_D435_INTRINSICS'], serial, (width, height))
    return D435(serial, width=width, height=height, fps=fps)


def hik_frames(url):
    with open_camera(url) as stream:
        boundary = stream_boundary(stream)
        _, previous = read_part(stream, boundary)
        last_new = monotonic()
        while True:
            _, payload = read_part(stream, boundary)
            if payload == previous:
                if monotonic() - last_new > 2.:
                    raise ArmError('STALE_FRAME', 'Hik MJPEG stopped updating')
                continue
            previous, last_new = payload, monotonic()
            yield jpeg(payload, (4024, 3036))
