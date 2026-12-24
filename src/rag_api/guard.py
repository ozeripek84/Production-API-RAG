"""Two small guards: a rate limit per client, and a pause for a model that keeps failing."""

import time


class RateLimit:
    """A bucket per client: `burst` questions at once, refilled at `per_minute`."""

    def __init__(self, per_minute: float, burst: int, clock=time.monotonic):
        self.per_second, self.burst, self.clock = per_minute / 60, burst, clock
        self.buckets: dict[str, tuple[float, float]] = {}  # client -> tokens left, at time

    def wait(self, client: str) -> float:
        """Take one token. 0 if there was one, otherwise the seconds until there is."""
        now = self.clock()
        if len(self.buckets) > 10_000:  # forget clients whose bucket is full again
            full = self.burst / self.per_second
            self.buckets = {c: b for c, b in self.buckets.items() if now - b[1] < full}
        left, at = self.buckets.get(client, (self.burst, now))
        left = min(self.burst, left + (now - at) * self.per_second)
        allowed = left >= 1
        self.buckets[client] = (left - allowed, now)
        return 0.0 if allowed else (1 - left) / self.per_second


class Breaker:
    """After `limit` failures in a row the model is not asked for `pause` seconds, then once as a trial."""

    def __init__(self, limit: int, pause: float, clock=time.monotonic):
        self.limit, self.pause, self.clock = limit, pause, clock
        self.failures, self.until = 0, 0.0

    @property
    def is_open(self) -> bool:
        return self.failures >= self.limit and self.clock() < self.until

    def allows(self) -> bool:
        if self.failures < self.limit:
            return True
        if self.clock() < self.until:
            return False
        self.until = self.clock() + self.pause  # this caller is the trial, the others keep waiting
        return True

    def succeeded(self) -> None:
        self.failures = 0

    def failed(self) -> None:
        self.failures += 1
        self.until = self.clock() + self.pause
