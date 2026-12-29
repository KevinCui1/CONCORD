"""Numerical checks on the distributed tables and model artifacts."""

import json
from pathlib import Path

import numpy as np
import pytest

import concord
from analysis import reproduce
from concord.audit.frozen_split import build_split, load_split
from workflow.cluster.campaign import validate_campaign


@pytest.mark.reproducibility
def test_split_reconstructed_from_design_only():
    split, roles = load_split(Path("config/frozen_locus_split.json"))
    manifest = Path("results/studies/M2.0_stress_benchmark/manifest.json")
    assert split == build_split(manifest)
    assert len(roles) == 200
    campaign = next(Path("results/studies").glob("M2.4*/production_campaign.frozen.json"))
    validate_campaign(json.loads(campaign.read_text()))


@pytest.mark.reproducibility
def test_paper_metrics():
    reproduce.main()


@pytest.mark.parametrize("method", concord.CORE_METHODS)
def test_two_cell_lookup(method):
    ref = json.loads(Path("results/saturation/heldout_two_cell_recalibration.json").read_text())
    expected = ref["fitted_map"][f"{method}|sat"]["constant_prediction"]
    assert concord.recalibrate(method, 1) == pytest.approx(expected, abs=1e-12)
    values = concord.recalibrate(method, [0.0, 0.25, 0.5, 0.9, np.nextafter(1.0, 0.0), 1.0])
    assert np.all(np.diff(values[:-1]) >= 0)
    assert values[-1] == expected
    if method == "susie_inf":
        assert values[-2] > 0.9 and values[-1] < 0.06


@pytest.mark.parametrize("invalid", [-1e-9, 1.00001, np.nan, np.inf])
def test_invalid_input(invalid):
    with pytest.raises(ValueError):
        concord.recalibrate("susie_inf", [0.7, invalid])


def test_cannot_apply_another_methods_map():
    with pytest.raises(ValueError):
        concord.recalibrate("unknown", 1.0)
