"""Bounded in-memory motion samples and rate-limited local telemetry."""
from collections import deque
from datetime import datetime, timezone


class ArmMonitor:
    def __init__(self, write, rate_hz=2., buffer_s=30.):
        if rate_hz <= 0 or buffer_s <= 0:
            raise ValueError("Telemetry rate and buffer duration must be positive")
        self.write = write
        self.interval = 1. / rate_hz
        self.buffer_s = buffer_s
        self.recent = deque(maxlen=max(1, int(buffer_s * 100)))
        self.last_written = None
        self.execution_id = None
        self.step_id = None
        self.phase = None

    def sample(self, now, data):
        row = {"timestamp": datetime.now(timezone.utc).isoformat(), "execution_id": self.execution_id,
               "step_id": self.step_id, "phase": self.phase, **data}
        self.recent.append((now, row))
        while self.recent and now - self.recent[0][0] > self.buffer_s:
            self.recent.popleft()
        if self.last_written is None or now - self.last_written >= self.interval:
            self.write(row)
            self.last_written = now


class AsyncTelemetry:
    """Write telemetry outside the motion loop with bounded memory and error propagation."""
    def __init__(self, write, capacity=256):
        from queue import Queue
        from threading import Thread

        self.queue = Queue(maxsize=capacity)
        self.write_row = write
        self.error = None
        self.thread = Thread(target=self._run, name="arm-telemetry", daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            row = self.queue.get()
            if row is None:
                return
            try:
                self.write_row(row)
            except Exception as error:
                self.error = error
                return

    def check(self):
        if self.error is not None:
            raise OSError(f"Telemetry write failed: {self.error}") from self.error

    def write(self, row):
        from queue import Full

        self.check()
        try:
            self.queue.put_nowait(row)
        except Full as error:
            raise OSError("Telemetry queue full") from error
        self.check()

    def close(self):
        from queue import Full

        self.check()
        try:
            self.queue.put(None, timeout=2)
        except Full as error:
            raise OSError("Telemetry queue did not drain") from error
        self.thread.join(timeout=2)
        self.check()
        if self.thread.is_alive():
            raise OSError("Telemetry writer did not stop")
