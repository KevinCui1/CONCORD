"""Input validation for summary statistics and LD."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Locus:
    """A locus with z-scores, frequencies and LD aligned in identical variant order."""

    z: np.ndarray
    R: np.ndarray
    maf: np.ndarray
    n: float
    chrom: int = 0
    bp_start: int = 0
    bp_end: int = 0
    variant_ids: list[str] | None = field(default=None)

    def __post_init__(self) -> None:
        self.z = np.asarray(self.z, dtype=float)
        self.R = np.asarray(self.R, dtype=float)
        self.maf = np.asarray(self.maf, dtype=float)
        p = self.z.size
        if self.R.shape != (p, p):
            raise ValueError(f"R must be {p}x{p} to match z (got {self.R.shape})")
        if self.maf.size != p:
            raise ValueError(f"maf must have length {p} to match z (got {self.maf.size})")
        if not np.isfinite(self.n) or self.n <= 0:
            raise ValueError(f"n must be a positive finite sample size (got {self.n})")
        if self.variant_ids is not None and len(self.variant_ids) != p:
            raise ValueError("variant_ids must match the number of variants")

    @property
    def n_variants(self) -> int:
        return int(self.z.size)

    @property
    def meta(self) -> dict:
        """``locus_meta`` dict in the shape :func:`features.diagnostics.r_only_features` expects."""
        return {"chrom": int(self.chrom), "bp_start": int(self.bp_start), "bp_end": int(self.bp_end)}

    @classmethod
    def from_arrays(cls, z, R, maf, n, *, chrom=0, bp_start=0, bp_end=0, variant_ids=None) -> "Locus":
        """Build a ``Locus`` directly from aligned arrays (the lowest-level constructor)."""
        return cls(z=z, R=R, maf=maf, n=n, chrom=chrom, bp_start=bp_start, bp_end=bp_end,
                   variant_ids=variant_ids)

    @classmethod
    def from_sumstats(cls, sumstats, ld, *, n=None, chrom=0, bp_start=0, bp_end=0) -> "Locus":
        """Build a ``Locus`` from a sumstats table + a reference-LD matrix already in variant order.

        ``sumstats`` is a mapping / DataFrame-like with either a ``z`` column or ``beta`` + ``se``
        (z = beta/se), plus ``maf`` (or ``af``/``af_alt``). ``ld`` is the p x p ``R`` matrix (an
        ``np.ndarray``) whose rows correspond to ``sumstats`` rows in order. ``n`` may be given
        explicitly; otherwise it is estimated per :func:`realdata.align` as the median of
        ``1 / (se^2 * 2 * maf * (1 - maf))`` when ``se`` is present.

        Allele-aware orientation onto a PolyFun LD block (strand-ambiguity drops, z-flips) lives in
        :func:`realdata.align.align_trait_to_block`; feed its output to :meth:`from_arrays` for that
        workflow. ``from_sumstats`` assumes ``sumstats`` and ``ld`` are already row-aligned.
        """
        cols = _as_columns(sumstats)
        maf = _pick(cols, ["maf", "af_alt", "af"])
        if maf is None:
            raise ValueError("sumstats needs a 'maf' (or 'af'/'af_alt') column")
        maf = np.asarray(maf, dtype=float)
        maf = np.where(maf > 0.5, 1.0 - maf, maf)            # fold allele frequency to MAF
        z = _pick(cols, ["z"])
        se = _pick(cols, ["se"])
        if z is None:
            beta = _pick(cols, ["beta"])
            if beta is None or se is None:
                raise ValueError("sumstats needs a 'z' column or both 'beta' and 'se'")
            z = np.asarray(beta, dtype=float) / np.asarray(se, dtype=float)
        z = np.asarray(z, dtype=float)
        if n is None:
            if se is None:
                raise ValueError("n must be supplied when sumstats has no 'se' column")
            se = np.asarray(se, dtype=float)
            denom = se * se * 2.0 * maf * (1.0 - maf)
            ok = np.isfinite(denom) & (denom > 0)
            if not ok.any():
                raise ValueError("cannot estimate n: no usable (se, maf) rows")
            n = float(np.median(1.0 / denom[ok]))
        R = np.asarray(ld, dtype=float)
        return cls.from_arrays(z, R, maf, n, chrom=chrom, bp_start=bp_start, bp_end=bp_end)


def _as_columns(obj) -> dict:
    """Normalize a DataFrame-like / mapping to a plain ``{column: array}`` dict."""
    if hasattr(obj, "to_dict") and not isinstance(obj, dict):     # pandas / polars
        try:
            d = obj.to_dict(as_series=False)                      # polars
        except TypeError:
            d = {k: np.asarray(v) for k, v in obj.to_dict(orient="list").items()}  # pandas
        return {k: np.asarray(v) for k, v in d.items()}
    if isinstance(obj, dict):
        return {k: np.asarray(v) for k, v in obj.items()}
    raise TypeError(f"unsupported sumstats type: {type(obj)!r}")


def _pick(cols: dict, names: list[str]):
    for nm in names:
        if nm in cols:
            return cols[nm]
    return None
