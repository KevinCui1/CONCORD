"""Plot locus z-scores, method-specific recovery estimates and locus resolvability."""

from __future__ import annotations

import numpy as np


def plot_result(result, path: str) -> str:
    """Render ``result`` to ``path`` (PNG) and return the path."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:                            # pragma: no cover - optional dep
        raise ImportError("plotting needs matplotlib: `pip install concord-finemap[plot]`") from exc

    z = np.abs(np.asarray(result.locus.z, dtype=float))
    fig, (ax_z, ax_t) = plt.subplots(1, 2, figsize=(11, 4))

    # Highlight the lead variant in the |z| track.
    lead = int(np.argmax(z))
    ax_z.scatter(np.arange(z.size), z, s=8, color="#7a7a7a")
    ax_z.scatter([lead], [z[lead]], s=40, color="#d62728", zorder=3, label="lead |z|")
    res = result.resolvability
    ax_z.set_title(f"locus |z|.  resolvability {res.value:.2f} "
                   f"[{int(res.level * 100)}% set: {res.band}]")
    ax_z.set_xlabel("variant index")
    ax_z.set_ylabel("|z|")
    ax_z.legend(loc="upper right", fontsize=8)

    # Hatch trust bars whose prediction set is non-singleton or empty.
    items = [(m, r.trust) for m, r in sorted(result.methods.items()) if r.trust is not None]
    if items:
        names = [m for m, _ in items]
        vals = [e.value for _, e in items]
        colors = ["#2ca02c" if e.band == "confident-yes"
                  else "#d62728" if e.band == "confident-no" else "#bbbbbb" for _, e in items]
        bars = ax_t.bar(names, vals, color=colors)
        for b, (_, e) in zip(bars, items):
            if e.band in {"ambiguous", "empty-set"}:
                b.set_hatch("//")
        ax_t.axhline(0.5, color="#999999", lw=0.8, ls="--")
    ax_t.set_ylim(0, 1)
    ax_t.set_title("concord-trust  (top-PIP calibrated; hatched = ambiguous/empty set)")
    ax_t.set_ylabel("P(top-PIP causal)")
    ax_t.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


__all__ = ["plot_result"]
