"""Verify the tables and the data plotted in Figures 2–4."""

import csv
import hashlib
import json
from pathlib import Path

import pytest

from figures import _provenance, _style, make_all


@pytest.fixture(scope="module")
def displays(tmp_path_factory):
    out = tmp_path_factory.mktemp("displays")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_provenance, "OUT_DIR", out)
        patch.setattr(_style, "OUT_DIR", out)
        for name in make_all.ORDER:
            make_all.build(name)
        yield out


@pytest.mark.parametrize("name", make_all.ORDER)
def test_evidence(displays, name):
    prov = json.loads((displays / f"{name}_provenance.json").read_text())
    assert prov["sources"]
    for source in prov["sources"]:
        data = Path(source["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == source["sha256"]
        tree = json.loads(data)
        for path, value in source["fields"].items():
            assert _provenance._traverse(tree, path, source["path"]) == value
    if name.startswith("fig"):
        assert (displays / f"{name}.pdf").read_bytes().startswith(b"%PDF")
        assert (displays / f"{name}.png").stat().st_size > 1000
    with (displays / f"{name}_data.csv").open() as f:
        rows = list(csv.DictReader(f))
    with Path(f"results/displays/{name}_data.csv").open() as f:
        assert rows == list(csv.DictReader(f))


def test_paper_populations(displays):
    with (displays / "table03_data.csv").open() as f:
        rows = {r["row_id"]: r for r in csv.DictReader(f)}
    assert len(rows) == 7
    assert rows["two_cell_dev"]["n"] == "280427"
    held = rows["two_cell_artifact"]
    assert held["n"] == "70362"
    assert "previously evaluated" in held["evidence_kind"]
    assert tuple(
        round(float(held[k]), 4) for k in ("auroc", "ece", "contrast_ci95_lo", "contrast_ci95_hi")
    ) == (0.8730, 0.0041, 0.0308, 0.0479)
    with (displays / "fig02_data.csv").open() as f:
        cells = list(csv.DictReader(f))
    for k1, expected in [(True, (38, 39)), (False, (147, 146))]:
        block = [r for r in cells if (r["K"] == "1") == k1]
        assert (
            tuple(
                sum(int(r[key]) for r in block)
                for key in ("n_significant", "complete_case_n_significant")
            )
            == expected
        )
