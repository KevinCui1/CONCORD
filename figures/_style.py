"""Shared dimensions, typography and colours for the two-column paper."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from ._provenance import OUT_DIR

# Preserve the print dimensions of the submitted figures.
SINGLE_COL_IN = 3.37   # 3.7% under the 3.4993 in body column
DOUBLE_COL_IN = 7.16   # 1.2% under the 7.249 in full text width
_WIDTHS = {"single": SINGLE_COL_IN, "double": DOUBLE_COL_IN}

# Okabe-Ito: colorblind-safe categorical palette, distinguishable in grayscale
# when paired with the linestyle/marker cycles below.
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}
CATEGORICAL = [
    OKABE_ITO["blue"],
    OKABE_ITO["vermillion"],
    OKABE_ITO["green"],
    OKABE_ITO["orange"],
    OKABE_ITO["purple"],
    OKABE_ITO["sky"],
]
LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 1))]
MARKERS = ["o", "s", "^", "D", "v", "P"]

# Sequential (magnitude only) and diverging (signed, centred at zero).
SEQUENTIAL = "viridis"
SEQUENTIAL_ALT = "cividis"
DIVERGING = "RdBu_r"

# Semantic colours used across figures for consistency.
COLOR_RAW = OKABE_ITO["vermillion"]      # raw PIP / uncalibrated baseline
COLOR_CALIBRATED = OKABE_ITO["blue"]     # concord-trust / concord-resolve head
COLOR_COMPARATOR = OKABE_ITO["green"]    # prespecified comparator (z_gap etc.)
COLOR_REFERENCE = "#7F7F7F"              # y=x diagonal, nominal level lines
COLOR_GRID = "#D9D9D9"

_RC = {
    "figure.dpi": 150,
    "savefig.dpi": 600,
    # Preserve the canvas size so embedded plots have the same font size.
    "savefig.bbox": None,
    "savefig.pad_inches": 0.01,
    "savefig.transparent": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.titlesize": 8,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": COLOR_GRID,
    "grid.linewidth": 0.4,
    "grid.linestyle": "-",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "lines.linewidth": 1.1,
    "lines.markersize": 3.0,
    "legend.frameon": False,
    "legend.handlelength": 2.0,
    "legend.borderaxespad": 0.3,
    "errorbar.capsize": 1.8,
    "image.cmap": SEQUENTIAL,
}


def apply() -> None:
    """Install the manuscript rcParams. Call once at the top of a display script."""
    mpl.rcParams.update(_RC)
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=CATEGORICAL)


def figure(width: str | float = "single", height: float = 2.4, **kwargs):
    """Create a figure at final print size. ``width`` is 'single', 'double', or inches.

    Constrained layout is the default and should stay on: it fits the axes to the
    declared canvas, so the saved file is exactly the width the manuscript column
    needs and Word never rescales it. Without it the figure saves narrow and every
    pinned point size inflates on placement.
    """
    w = _WIDTHS[width] if isinstance(width, str) else float(width)
    kwargs.setdefault("layout", "constrained")
    return plt.subplots(figsize=(w, height), **kwargs)


def panel_label(ax, letter: str, dx: float = -0.16, dy: float = 1.04) -> None:
    """Bold lower-case panel label, e.g. (a), positioned outside the axes."""
    ax.text(
        dx, dy, f"({letter})",
        transform=ax.transAxes,
        fontsize=8, fontweight="bold",
        va="bottom", ha="left",
    )


def reference_line(
    ax,
    kind: str = "diagonal",
    value: float | None = None,
    label: str | None = None,
    on_top: bool = False,
):
    """Draw a y=x diagonal or a horizontal/vertical nominal-level reference.

    Set ``on_top=True`` when the data is expected to lie along the reference -- a
    well-calibrated reliability curve sits exactly on the diagonal and will hide it
    otherwise, which removes the only thing that makes the panel readable. Always
    pass ``label`` for a diagonal so the legend says what the line means.
    """
    common = dict(
        color=COLOR_REFERENCE,
        linewidth=0.7,
        linestyle=(0, (4, 2)),
        zorder=5 if on_top else 1,
    )
    if kind == "diagonal":
        return ax.plot([0, 1], [0, 1], label=label, **common)
    if kind == "hline":
        if value is None:
            raise ValueError("value is required for a horizontal reference line")
        return ax.axhline(value, label=label, **common)
    if kind == "vline":
        if value is None:
            raise ValueError("value is required for a vertical reference line")
        return ax.axvline(value, label=label, **common)
    raise ValueError(f"unknown reference line kind: {kind!r}")


def save(fig, name: str, emf: bool = True) -> list[Path]:
    """Write the PDF master, a 600 dpi PNG, and (if Inkscape is present) an EMF for Word.

    Word does not embed PDF/EPS vectors reliably. Use the EMF in the manuscript if
    it exists, otherwise the PNG. Keep the PDF as the archival master.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUT_DIR / f"{name}.pdf"
    png = OUT_DIR / f"{name}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=600)
    written = [pdf, png]
    if emf:
        out = to_emf(pdf)
        if out is not None:
            written.append(out)
    return written


def to_emf(pdf_path: Path) -> Path | None:
    """Convert a PDF to EMF via Inkscape, for embedding in the .doc manuscript."""
    inkscape = shutil.which("inkscape")
    if inkscape is None:
        return None
    emf = pdf_path.with_suffix(".emf")
    try:
        subprocess.run(
            [inkscape, str(pdf_path), "--export-type=emf", f"--export-filename={emf}"],
            capture_output=True, check=True, timeout=120,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    return emf if emf.exists() else None


def check_min_font_size(fig, floor_pt: float = 7.0) -> list[str]:
    """Report any text in the figure below the readable floor. Call before save()."""
    offenders = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_text():
            continue
        size = t.get_fontsize()
        if size < floor_pt:
            offenders.append(f"{t.get_text()[:40]!r} at {size:g} pt")
    return offenders
