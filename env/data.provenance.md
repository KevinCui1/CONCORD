# Data and software sources

## Included data

[Checksums and generators](../data/artifact_manifest.json) cover the derived tables and reference results.

| File | Contents |
|---|---|
| [Trust table](../data/derived/trust_table.parquet) | 350,789 completed single-causal runs, including held-out loci. Apply the [split](../config/frozen_locus_split.json) before fitting. |
| [Diagnostics](../data/derived/per_run_diagnostics.parquet) | 288,000 attempted development runs, including failures. Join successful runs on `ld_id`, `ld_tier`, `tau2_factor`, `rep` and `method`. |
| [Pan-UKBB](../results/realdata/) | Locus selection, method outputs and predictions for ten traits. |

## Reference panels

[UKBB-LD](../data/ukbb_ld/provenance.m2.csv) uses PolyFun GRCh37 blocks and baselineLF frequencies. The [LD reader](../src/concord/harness/_vendor/polyfun_ld.py) follows [PolyFun's load_ld_npz](https://github.com/omerwe/polyfun/blob/8b17b4ec87fde11f8d216c049c08d1420cd25de6/finemapper.py), reconstructing the symmetric matrix as `M + M.T`.

[1000 Genomes Phase 3](../data/1000g/provenance.csv) supplies the [mismatched panels](../data/oos_ld/provenance.csv). [Pan-UKBB records](../data/panukbb/provenance.csv) identify the summary statistics. [Checksums](../data/reference_files.csv) refer to the local reference files. Source terms apply.

## Fine-mappers

- SuSiE-inf is bundled at the revision in [NOTICE](../NOTICE).
- Single-causal runs used R 4.6.0 and [susieR 0.16.5](r-susieR.lock.json), inferred from build and campaign timestamps. The [multi-causal image](../workflow/cluster/Dockerfile) uses R 4.5.2 and susieR 0.16.3.
- Install [RSparsePro_LD](https://github.com/zhwm/RSparsePro_LD/tree/85f1a6ee1990bde3719f8358685e5c5f5efd7420) separately as `rsparsepro_ld`. The evaluated file's SHA-256 was `01830eb21caf3ad67ac4c8fc481858bfed77dc5bdd6b21a1c0e9871079a984e3`. The paper reports a later copy that differs only in commented code.
