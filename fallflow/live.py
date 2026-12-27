"""Bounded-latency camera reader. The producer owns the capture until it exits."""

import threading
import time


class Latest:
    def __init__(self, capture):
        self.cap = capture
        self.cond = threading.Condition()
        self.slot = None
        self.finished = False
        self.stop = False
        self.dropped = 0
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            while not self.stop:
                ok, frame = self.cap.read()
                if not ok:
                    break
                stamp = time.monotonic()
                with self.cond:
                    if self.slot is not None:
                        self.dropped += 1
                    self.slot = (frame, stamp)
                    self.cond.notify()
        finally:
            self.cap.release()
            with self.cond:
                self.finished = True
                self.cond.notify_all()

    def get(self):
        with self.cond:
            self.cond.wait_for(lambda: self.finished or self.slot is not None)
            result = self.slot
            self.slot = None
            return result

    def close(self):
        self.stop = True
        self.thread.join(timeout=1.0)
