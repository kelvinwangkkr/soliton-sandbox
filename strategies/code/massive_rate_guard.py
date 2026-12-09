#!/usr/bin/env python3
"""Hard Rate-Limit & Nightly-Loader Blackout Guard for Shared MASSIVE_API_KEY.

Operational rules (Kelvin):
  1. MASSIVE_API_KEY is shared with SOLITON's nightly loaders -> hard blackout 02:00-04:00 AM ET.
  2. Stay strictly under ~5 requests/min -> enforces >= 12.5 seconds between consecutive HTTP calls.
  3. Never prints API keys.
"""

from __future__ import annotations

import datetime as dt
import time
from zoneinfo import ZoneInfo


ET_TZ = ZoneInfo("America/New_York")
MIN_INTERVAL_SEC = 12.5     # 60 / 12.5 = 4.8 req/min (strictly < 5 req/min)
BLACKOUT_START_HR = 2       # 02:00 AM ET
BLACKOUT_END_HR = 4         # 04:00 AM ET


def is_massive_blackout_window(now_utc: dt.datetime | None = None) -> bool:
    """Return True if current America/New_York time is inside the 02:00-04:00 AM ET nightly-loader window."""
    now = now_utc or dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    et = now.astimezone(ET_TZ)
    return BLACKOUT_START_HR <= et.hour < BLACKOUT_END_HR


class MassiveRateLimiter:
    """Enforces 02:00-04:00 AM ET blackout + <= 4.8 req/min pacing for shared Massive key."""

    def __init__(self, min_interval_sec: float = MIN_INTERVAL_SEC) -> None:
        self.min_interval_sec = max(min_interval_sec, 12.0)
        self._last_call_mono: float = 0.0

    def acquire(self, now_utc: dt.datetime | None = None) -> None:
        if is_massive_blackout_window(now_utc):
            raise RuntimeError(
                "BLOCK_MASSIVE_BLACKOUT: 02:00-04:00 AM ET reserved for SOLITON nightly loaders."
            )
        now_m = time.monotonic()
        elapsed = now_m - self._last_call_mono
        if self._last_call_mono > 0 and elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_call_mono = time.monotonic()
