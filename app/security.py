"""How often one visitor may ask. Invariant 6.

`/ask` is public and every question is billed, so each client IP gets a fixed
number per hour. Ported from SitRep without its webhook token: Footnote has
nothing to authenticate.

This module knows nothing about FastAPI on purpose. It answers "may this key go
again?"; the route decides which header the key comes from and what HTTP status
a no deserves.
"""

import time
from collections import deque
from collections.abc import Callable


class RateLimiter:
    """At most `limit` requests per key in any rolling `window_seconds`.

    Rolling, not fixed. A fixed window resets at the top of the hour, so 10
    requests at 10:59 and 10 more at 11:00 make 20 in two minutes. Here a
    request stops counting exactly `window_seconds` after it was recorded.

    Lives in this process only: a restart, a deploy or a sleep empties it.
    """

    def __init__(
        self, limit: int, window_seconds: float, clock: Callable[[], float] | None = None
    ) -> None:
        """Build a limiter that has seen no requests. A limit of 0 refuses everyone.

        `clock` defaults to `time.monotonic`: a wall clock that jumps backwards
        would bring old requests back into the window.
        """
        self._limit = limit
        self._window_seconds = window_seconds
        self._clock = clock if clock is not None else time.monotonic
        self._count_per_key: dict[str, int] = {}
        self._time_and_key: deque[tuple[float, str]] = deque()

    def allow(self, key: str) -> bool:
        """Return True and record the request if `key` may go ahead; otherwise False.

        Checking and recording are one step, so two requests can't both take
        the last free slot. A refused request records nothing: if it counted, a
        page that retries while blocked would keep itself blocked forever.

        A key with no live requests is dropped, not kept at zero. Anyone can
        add a key, and a dict that only grows is a memory leak. The queue is in
        time order, so expiring stops at the first request that still counts.
        """
        now = self._clock()

        while self._time_and_key and self._time_and_key[0][0] + self._window_seconds <= now:
            _, expired = self._time_and_key.popleft()
            self._count_per_key[expired] -= 1
            if self._count_per_key[expired] == 0:
                del self._count_per_key[expired]

        if self._count_per_key.get(key, 0) >= self._limit:
            return False

        self._time_and_key.append((now, key))
        self._count_per_key[key] = self._count_per_key.get(key, 0) + 1
        return True

    def __len__(self) -> int:
        """Return the number of keys held, so a test can prove idle ones are dropped."""
        return len(self._count_per_key)
