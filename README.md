# DPDEL: exact deletion for differentially private synthetic data

## What it does

DPDEL maintains a differentially private synthetic table while records are deleted from the private data.
After each batch of deletions, the new synthetic table is distributed exactly as a fresh run of the generator on the remaining records.
The measurement noise is correlated across releases through an exact noise design: independent, AR(1), binary tree, normalised square root, OPT-Sigma or STAB-Sigma.
Consecutive synthetic tables are coupled row by row with a per-row maximal coupling, so only a small fraction of rows changes between releases.
Each person's privacy loss over the whole release sequence has a closed form in zero-concentrated differential privacy (zCDP).

## Repository layout

| Folder | Contents |
|---|---|
| `dpdel/` | The package: data loading and encoding, MST and PrivBayes synthesizers, noise designs, coupling, accounting, attacks and metrics |
| `experiments/` | Experiment runners (`run_*.py`), the scripts that aggregate their outputs into summary tables (`report_*.py`), the dataset download scripts (`download_*.py`) and integrity helpers |
| `scripts/` | Noise-design certificates, figure drawing and reference implementations of the noise designs |
| `tests/` | Unit and integration tests (`pytest`) |
| `third_party/private-pgm/` | Vendored copy of Private-PGM (Apache 2.0, see its `NOTICE` and `LICENSE`) |
| `data/raw/` | Dataset registries (OpenML ID, version, shape, SHA-256). The downloaded CSV files go here |
| `results/<experiment>/` | Summary CSV and JSON files of every experiment |
| `results/figure_data/` | The data behind every figure |
| `results/certificates/` | Noise-design certificates |
| `results/figures/` | The figures as vector PDF |

## Installation

The results were produced with Python 3.11.9 on CPU.

```
pip install -r requirements.txt
```

Private-PGM is vendored in `third_party/private-pgm` and is put on the import path by `dpdel/mst_real.py`; it does not need a separate install.

## Data

Five OpenML benchmarks are used:

| Dataset | OpenML ID | Download script |
|---|---|---|
| Adult | 1590 | `experiments/download_data.py` |
| Bank Marketing | 1461 | `experiments/download_data.py` |
| Mushroom | 24 | `experiments/download_data.py` |
| Electricity | 151 | `experiments/download_b2.py` |
| Census Income | 4535 | `experiments/download_v3.py` |

Each script writes `data/raw/<name>.csv`. The loaders check every file against the shape and SHA-256 hash recorded in `data/raw/datasets*.json` and stop if they differ.

Encoding (`dpdel/data.py`):
- missing values get their own level;
- numeric attributes are cut into 8 equal-width bins;
- categorical attributes with more than 16 levels keep their 15 most frequent levels plus OTHER;
- the encoded table is split 80/20 into a private part and a public held-out part, stratified, with seed 0.

ACS scalability data: the U.S. Census Bureau's ACS PUMS 2024 one-year person file (`csv_pus.zip`) and its data dictionary (`PUMS_Data_Dictionary_2024.csv`).
- Put both files in `data/acs_pums_2024/`. They are not included here.
- `dpdel/acs.py` prepares them. It keeps adults (AGEP >= 18) and builds a public domain from the data dictionary and fixed cut points, without looking at the data.
- The domain covers 40 attributes in a fixed nesting order. The cut points are in `CUTS` in `dpdel/acs.py`, and the resulting domain is in `results/campaign_b6/acs_domain.csv`.
- The scalability runs use the first 20 attributes, plus 10 and 30 attributes at n = 250,000.
- The first 100,000 shuffled rows form the public holdout.
- The encoded table is cached in `results/campaign_b6/cache/`.

## Reproducing results

Every runner is started from the repository root, for example `python experiments/run_campaign_b6.py`, and writes into the folder shown. Then `python experiments/report_<name>.py` aggregates that folder into the summary CSV files.

Some runners read the outputs of earlier ones, so run them in the order listed. Most runners first run the test suite, and some also check hash ledgers of earlier result folders (`experiments/*_hashes.py`).

All computation runs on CPU; no GPU is needed.

| What it measures | Runner | Output folder |
|---|---|---|
| Per-release comparison of DPDEL-I against regeneration: churn, marginal TV and TSTR accuracy (equivalence tests) | `run_campaign_b2.py`, Stage 4 of `run_campaign_b3.py` | `results/campaign_b2`, `results/campaign_b3` |
| PrivBayes grid on five datasets | `run_campaign_b3.py`, Stage 1 | `results/campaign_b3` (`pb_summary.csv`) |
| Attacks on the release sequence and their privacy ceilings | `run_pilot_v3.py`, `run_campaign_b1.py`, `run_campaign_b4.py` | `results/pilot_v3`, `results/campaign_b1`, `results/campaign_b4` |
| Equal lifetime budget comparison of all noise designs | `run_campaign_b6.py`, Stage A | `results/campaign_b6` (`budget_matched_*.csv`) |
| STAB-Sigma frontier | `run_campaign_b6.py`, Stage B | `results/campaign_b6` (`stab_check_summary.csv`, `stab_frontier.csv`) |
| 30-update run | `run_campaign_b6.py`, Stage C | `results/campaign_b6` (`longhorizon30_summary.csv`) |
| Deletion regimes | `run_campaign_b6.py`, Stage D | `results/campaign_b6` (`regimes_summary.csv`) |
| ACS scalability up to 2 million records | `run_campaign_b6.py`, Stage E | `results/campaign_b6` (`scale_*.csv`) |
| Controlled structure persistence | `run_campaign_b5.py`, Stage 3; `run_campaign_b5b.py` | `results/campaign_b5`, `results/campaign_b5b` (`persistence_*.csv`) |
| Public-holdout domain check | `run_campaign_b5.py`, Stage 2 | `results/campaign_b5` (`domain_holdout_summary.csv`) |

Earlier exploratory runs are in `run_pilot_v1.py` and `run_pilot_v2.py`, with their outputs in `results/pilot_v1` and `results/pilot_v2`. `run_campaign_b5.py` also measures downstream utility (Stage 1) and long-horizon attacks (Stage 4).

Only summary files are included. The per-trial and per-release logs are regenerated by the runners.

## Noise-design certificates

`scripts/certify_noise_designs.py` checks two noise designs numerically:

- **OPT-Sigma**, for every horizon K = 1 to 60:
  - it computes the minimax design over unit-diagonal correlation matrices;
  - it certifies the design with a Lagrange dual lower bound;
  - it reports the worst-case loss, the dual bound, their gap, the diagonal error, the smallest eigenvalue and the mean lag-1 correlation.
- **STAB-Sigma**, for K = 5 and 10:
  - it solves the convex SDP for the most stable design whose worst-case loss stays within (1 + kappa) times the OPT-Sigma value;
  - it builds a rigorous dual upper bound from the solver's multipliers;
  - this step needs the optional `cvxpy` and `clarabel` packages and is skipped without them.

```
python scripts/certify_noise_designs.py --out results/certificates
```

`results/certificates/` holds:
- `opt_sigma_certificates.csv` and `opt_sigma_designs.npz` (the designs, dual weights and multipliers);
- `stab_sigma_sdp.csv` and `stab_sigma_designs.npz`.

## Figures

```
python scripts/make_figures.py
```

This reads `results/figure_data/` and writes five PDF figures to `results/figures/`:
- noise designs;
- churn gain and structure persistence;
- equal-budget Pareto fronts;
- ACS scalability;
- churn against predicted displacement and the 30-update run.

## Tests

```
python -m pytest -q
```

Tests that load the benchmarks need the CSV files in `data/raw/` (see Data).

## License

MIT (see `LICENSE`). The vendored code in `third_party/` keeps its own license.
