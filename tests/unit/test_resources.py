"""Cross-platform peak-RSS measurement (Linux ru_maxrss is KiB, macOS bytes)."""

from __future__ import annotations

import importlib

import concord.harness.resources as res


def test_peak_rss_positive_and_consistent():
    b = res.peak_rss_bytes()
    gb = res.peak_rss_gb()
    assert b > 0
    assert gb == b / 1e9


def test_linux_kib_conversion_applied(monkeypatch):
    """On Linux the KiB→bytes ×1024 factor must be applied (the historical ~1024× under-report bug)."""
    import platform
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    r = importlib.reload(res)
    try:
        assert r._RU_MAXRSS_TO_BYTES == 1024
        # A 1 GiB peak reported by Linux as ru_maxrss=1048576 KiB must read as ~1.07 GB, not ~0.001 GB.
        monkeypatch.setattr(r.resource, "getrusage",
                            lambda who: type("RU", (), {"ru_maxrss": 1_048_576})())
        assert r.peak_rss_gb() > 1.0
    finally:
        importlib.reload(res)  # restore host-platform module state for other tests


def test_macos_reports_bytes_directly(monkeypatch):
    import platform
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    r = importlib.reload(res)
    try:
        assert r._RU_MAXRSS_TO_BYTES == 1
    finally:
        importlib.reload(res)
