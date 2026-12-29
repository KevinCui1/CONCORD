# CONCORD

Code and data for Kevin Cui, [*Saturated Posterior Inclusion Probabilities Under LD Mismatch: An Aggregation Failure and Its Correction*](https://doi.org/10.1109/ICIIBMS70799.2026.11842223), ICIIBMS 2026, pp. 51–58.

## Objective

How often does a fine-mapper identify the causal variant when its maximum posterior inclusion probability (PIP) reaches exactly 1.0?

## Method

CONCORD compares SuSiE-inf, SuSiE-RSS and RSparsePro across 200 loci under matched and mismatched linkage disequilibrium (LD). Each method gets a separate recovery estimate for exact ones and an isotonic calibration curve for lower values.

## Study status

Published. The single-causal benchmark includes 350,789 completed runs. On 40 held-out loci, recalibration improved AUROC from 0.8342 to 0.8730 and reduced expected calibration error from 0.0567 to 0.0041. Calibration of the learned scores did not generalize to multi-causal simulations. The Pan-UKBB analysis measures consistency without causal labels.

## Usage

From the repository root with Python 3.11, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c env/paper.txt -e '.[test]'
python -m analysis.reproduce
```

For a completed run, pass the **unrounded** maximum PIP. The result estimates top-variant recovery under the simulation design.

```python
from concord import recalibrate

recalibrate("susie_inf", 1.0)  # 0.0533
```

[Methods and reproduction](docs/methods.md) · [Data sources](env/data.provenance.md) · [Citation](CITATION.cff) · [Licenses](NOTICE)
