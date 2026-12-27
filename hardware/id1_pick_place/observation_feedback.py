"""Additional per-session latch for the controller's 500 ms rich-report limit."""
from threading import Lock
from time import monotonic
from arm.geometry import ArmError


class ObservationFeedback:
    def __init__(self, clock=monotonic):
        self.clock = clock
        self.lock = Lock()
        self.last = clock()
        self.count = 0
        self.peak = 0.

    def report(self, _):
        with self.lock:
            now = self.clock()
            self.peak = max(self.peak, now - self.last)
            self.last = now
            self.count += 1

    def verify(self):
        with self.lock:
            self.peak = max(self.peak, self.clock() - self.last)
            if not self.count or self.peak > .5:
                raise ArmError("ROBOT_REPORT_STALE", f"ROBOT_REPORT_STALE max interval={self.peak:.3f}s")
