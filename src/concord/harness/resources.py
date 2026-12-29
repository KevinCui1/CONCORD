"""Cross-platform process resource measurement.

``resource.getrusage(...).ru_maxrss`` reports peak resident-set size in **different units per OS**:
bytes on macOS/BSD, but **kibibytes on Linux**. The historical harness divided ``ru_maxrss`` by
``1e9`` unconditionally, so on Linux peak RAM was under-reported
by ~1024× and the RAM-budget guards could never trip. This module normalizes to bytes first.
"""

from __future__ import annotations

import platform
import resource

# macOS reports bytes and Linux reports KiB.
_RU_MAXRSS_TO_BYTES = 1024 if platform.system() == "Linux" else 1


def peak_rss_bytes() -> int:
    """Peak resident set size of this process, in bytes (unit-normalized across OSes)."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * _RU_MAXRSS_TO_BYTES


def peak_rss_gb() -> float:
    """Peak resident set size of this process, in GB (1e9 bytes)."""
    return peak_rss_bytes() / 1e9
