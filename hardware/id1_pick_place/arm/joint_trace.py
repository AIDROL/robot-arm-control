"""Batch-wide joint measurements from one read-only rich report subscriber.
All timestamps are host monotonic seconds. No SDK requests in callbacks.
"""
from contextvars import ContextVar
from contextlib import contextmanager
import json
from queue import Queue, Full
from threading import Thread
from time import monotonic
import numpy as np
from .geometry import ArmError

CURRENT = ContextVar('unified_batch_recorder', default=None)


@contextmanager
def session_lock(ip):
    # Only an already locked unified batch may borrow its own lock, in this thread.
    from .safety import controller_lock
    trace = CURRENT.get()
    if trace is None:
        with controller_lock(ip):
            yield
    else:
        if trace.ip != ip or not trace.locked:
            raise ArmError('CONTROLLER_CONFIGURATION_CHANGED')
        yield


class JointTrace:
    def __init__(self, folder, ip, *, native_scope=None):
        if native_scope not in (None, '21', 'six'):
            raise ValueError('Invalid native scope')
        self.native_scope = native_scope
        self.native = native_scope is not None
        self.folder, self.ip = folder, ip
        self.locked = False
        self.queue = Queue(maxsize=8192)
        self.latest = None
        self.error = None
        self.segment = 0
        self.phase = 'entry'
        self.marker = 0
        self.reader = None
        self._thread = Thread(target=self._writer, daemon=True)

    def _writer(self):
        try:
            with (self.folder/'feedback.jsonl').open('x', buffering=1) as fp:
                while True:
                    row = self.queue.get()
                    if row is None:
                        return
                    fp.write(json.dumps(row, allow_nan=False, separators=(',',':'))+'\n')
        except Exception as exc:
            self.error = str(exc)

    def push(self, event, **fields):
        try:
            self.queue.put_nowait(dict(t=monotonic(), event=event, marker=self.marker,
                                       phase=self.phase, segment=self.segment, **fields))
        except Full:
            self.error = 'feedback queue full'

    def feedback(self, data):
        try:
            q = np.asarray(data['joints'], dtype=float)
            if q.shape != (7,) or not np.isfinite(q).all():
                raise ValueError('invalid seven-axis feedback')
            speeds = data.get('joint_speed_rad_s')
            if speeds is not None:
                speeds = np.asarray(speeds,dtype=float)
                speeds = speeds.tolist() if speeds.shape==(7,) and np.isfinite(speeds).all() else None
            self.push('report', q=q.tolist(), speed_rad_s=speeds, tcp=data.get('cartesian'),
                      state=data.get('state'), queue=data.get('cmdnum'),
                      error=data.get('error_code'), warning=data.get('warn_code'))
            self.latest = monotonic()
        except Exception as exc:
            self.error = str(exc)

    def guard(self):
        if self.error or self.latest is None or monotonic()-self.latest > .5:
            raise ArmError('JOINT_FEEDBACK_UNAVAILABLE', self.error or 'stale rich report')

    def begin_native(self, cmd, scale=1., *, verified=None):
        self.guard()
        self.segment += 1
        line = cmd.line
        # A MoveL carries a pose only. The seven-axis IK is a reference.
        evidence = {} if verified is None else dict(verified_q_rad=verified[0],verified_tcp_m=verified[1])
        np.savez(self.folder/f'stroke-{self.segment:04d}.npz',
                 t_s=line.t_s, q_rad=line.q_rad, tcp_m=line.tcp_m,
                 reference_m=line.reference_m, alignment=line.alignment,
                 predictor=str(line.metrics.get('control','')),**evidence,
                 native=cmd.kind, target=cmd.line.q_end if cmd.kind=='MoveJ' else line.reference_m[-1],
                 speed=cmd.speed, acc=cmd.acceleration)
        self.push('prepared', count=1, speed_scale=scale, native=cmd.record())

    def begin(self, line, points, scale):
        self.guard()
        self.segment += 1
        np.savez(self.folder/f'stroke-{self.segment:04d}.npz',
                 t_s=line.t_s, q_rad=line.q_rad, tcp_m=line.tcp_m,
                 reference_m=line.reference_m, alignment=line.alignment,
                 commands_rad=np.array([p.angles for p in points]),
                 speed=np.array([p.speed for p in points]),
                 acc=np.array([p.acceleration for p in points]),
                 radius=np.array([p.radius for p in points]))
        self.push('prepared', count=len(points), speed_scale=scale)

    @contextmanager
    def capture(self, cfg):
        from .xarm import XArm
        from .safety import controller_lock
        with controller_lock(self.ip):
            self._thread.start()
            try:
                self.reader = XArm.connect(cfg, feedback=self.feedback)
                self.guard()
                self.locked = True
                token = CURRENT.set(self)
                try:
                    self.push('session_start')
                    yield self
                    self.guard()
                finally:
                    self.push('session_end')
                    CURRENT.reset(token)
                    self.locked = False
            finally:
                try:
                    if self.reader is not None:
                        self.reader.disconnect()
                finally:
                    if self._thread.is_alive():
                        try:
                            self.queue.put(None,timeout=2.)
                        except Full:
                            self.error = 'feedback log blocked'
                        self._thread.join(3.)
                    if self.error or self._thread.is_alive():
                        raise ArmError('JOINT_TRACE_INCOMPLETE', self.error or 'writer blocked')
