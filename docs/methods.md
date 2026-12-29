# Methods and reproduction

## Simulations

The [200 loci](../results/studies/M2.0_stress_benchmark/manifest.json) use central windows of up to 3,000 variants from 3 Mb UKBB-LD blocks. Median window span was 421 kb, with a median of 1,851.5 variants after alignment.

Each locus has 50 replicates per combination of three LD references (matched UKBB, 1000 Genomes EUR, EUR plus SAS) and four background multipliers (0, 0.5, 2, 5) divided by variant count. At N = 100,000, the expected causal z changed from 5 to 8 after [pilot diagnostics](../results/studies/M1.4_gate_eval/phase2a/beta_selection.json) showed infrequent credible sets.

A method recovers the planted variant if it ranks first by PIP, breaking ties by lowest variant index. Each successful method contributes one row per replicate and cell. Complete cases require all three methods. The RSparsePro wrapper always reports convergence.

## Calibration and evaluation

In Tables II and III, the correction uses each method's observed recovery rate at `top_pip == 1.0` and isotonic regression below one. Total inclusion mass enters the logistic comparator only. Trust uses 29 diagnostics, the method and its maximum PIP. Resolvability uses 17 pre-run diagnostics to predict whether any completed method succeeds.

Development uses five chromosome-disjoint folds. The final correction uses all 160 development loci. The learned models use [separate chromosome groups](../config/frozen_locus_split.json) for training, isotonic fitting and label-set calibration (120, 20 and 20 loci). The same 40 held-out loci were [evaluated first for the learned models](../config/evaluation_events.json) and later for the correction. They can share chromosomes with development loci.

AUROC assigns half credit to ties. Expected calibration error uses ten equal-width bins. Intervals use 1,000 whole-locus resamples. Label-set coverage is empirical.

## Interpretation

The [selector](../results/studies/M3.0_diagnostics_selector/g3_results.json) missed its performance threshold. The [method-specific guard](../results/studies/M3.1_target_audit/arm_c_sensitivity.json) did not improve enough over locus difficulty. At two, three and five causal variants, the simulation also changed effect signs and total variance assumptions. Held-out trust AUROC fell below raw PIP (0.700 versus 0.751).

Pan-UKBB retention requires the same top variant and PIP of at least 0.9 before and after down-sampling. Of 2,106 returned runs, 50 were marked non-converged (45 SuSiE-RSS, five SuSiE-inf). Filtering them leaves 352 of 353 high-confidence calls. On the original 353, replacing stored-order tie breaking with average ranks changes trust AUROC from 0.5735 to 0.5692 and resolvability from 0.6237 to 0.6213. [Sensitivity estimates](../results/saturation/summary.json) accompany the published results.

## Reproduction

After [installation](../README.md#usage), run these commands from the repository root.

```bash
python -m workflow.verify_release
python -m analysis.reproduce
python -m figures.make_all
python -m pytest -q
```

The analysis refits the correction and checks held-out predictions and Pan-UKBB counts. Figures 2–4 and Tables I–III use saved results and write to `figures/out/`. [Figure 1](../figures/src/fig01_pipeline.svg) is a schematic. [Display values](../results/displays/) are available as CSVs. Tests requiring unavailable backends or LD blocks skip automatically.

For individual analyses, run `python -m` followed by the module and arguments below. Outputs go to `results/work/`.

| Analysis | Module and arguments |
|---|---|
| Figure 3 | `analysis.saturation.ladder` |
| Table II | `analysis.saturation.attribution` |
| Table III | `analysis.saturation.baselines`, `analysis.saturation.heldout --bootstrap` |
| Held-out models | `concord.audit.sealed_final_eval --out results/work/heldout_heads.json` |
| Pan-UKBB | `analysis.realdata.evaluate_g5`, `analysis.saturation.summary` |

### Full simulations

Use a separate checkout with over 300 GB of storage, Bash, curl, bcftools and the [study backends](../env/data.provenance.md). For the single-causal benchmark, run

```bash
bash analysis/milestones/M2.0_stress_benchmark/run_full_m2.sh 1
python -m analysis.saturation.diagnostics --workers 1 --reps 50
python -m concord.trust.build_trust_table --out results/work/trust_table.parquet
```

The [multi-causal workflow](../workflow/cluster/) requires external worker images and replicate shards for a full rerun. Figure 2 uses saved reductions.

### Dependencies

Load only trusted Joblib models. CI reports two advisories without listed fixes at review time. The workflow uses neither [LightGBM SHAP with text models](https://github.com/advisories/GHSA-fhjh-xqqj-cjf5) nor [Pillow ImageMath](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).
