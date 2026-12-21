# WDO

**Exact calendar audits for expected shortfall rankings**

Replication package for *When Does One Market Episode Reverse an Expected Shortfall Ranking?* WDO tests how sensitive a historical expected shortfall (ES) ranking is to omitting the same stretch of market dates for every candidate portfolio.

[Quick start](#quick-start) · [Data](#data) · [Replication](#replication) · [Output guide](#output-guide)

## How the audit works

```mermaid
flowchart LR
    A["Omit one common date interval"] --> B["Drop every return path that overlaps it"]
    B --> C["Recompute each portfolio's ES"]
    C --> D["Compare the ranking and ES margins"]
```

The scan evaluates every contiguous episode within a chosen session budget. It reports the shortest reversal, the dated episode giving a challenger its largest ES advantage, and whether the historical winner stays within a specified margin throughout the audit.

## Quick start

Use macOS or Linux with Git, Python 3, `curl`, and a C++17 compiler. The native build uses `c++`. Set `CXX` to select another compiler.

```bash
git clone https://github.com/TheNeuroneLab/WDO.git
cd WDO
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/study.py --verify-only
```

> [!TIP]
> Start with `--verify-only`. It builds the C++ scan and checks weighted and unweighted episode scores against direct calculations using synthetic data.

## Data

Place the six ZIP files in `data/`. Both data sources are analyzed through December 31, 2025.

| Provider | Inputs |
| --- | --- |
| [Kenneth R. French Data Library][french] | Five daily equity panels covering U.S. industries and regional size and book-to-market portfolios |
| [European Central Bank][ecb] | Historical euro reference rates for nine currencies |

> [!IMPORTANT]
> The download commands fetch the current provider archives. Use the SHA-256 values below to identify the original study files. The reproduction checks compared both the ZIP hashes and the returns through the study cutoff.

<details>
<summary>Download the six input archives</summary>

```bash
(
  set -e
  mkdir -p data
  french_url=https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp
  for archive in \
    12_Industry_Portfolios_daily_CSV.zip \
    Europe_6_Portfolios_ME_BE-ME_Daily_CSV.zip \
    Japan_6_Portfolios_ME_BE-ME_Daily_CSV.zip \
    Asia_Pacific_ex_Japan_6_Portfolios_ME_BE-ME_Daily_CSV.zip \
    North_America_6_Portfolios_ME_BE-ME_Daily_CSV.zip
  do
    curl --fail --location "$french_url/$archive" --output "data/$archive"
  done
  curl --fail --location https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip \
    --output data/ECB_eurofxref-hist.zip
)
```

</details>

<details>
<summary>Study archive checksums (SHA-256)</summary>

Run `shasum -a 256 data/*.zip` on macOS or `sha256sum data/*.zip` on Linux and compare the results with these values.

```text
0c26ec29d943a559afe70205947e7053ab5d97687c808dea7da5fb0958c76d08  data/12_Industry_Portfolios_daily_CSV.zip
9cd2650621d4b705a23c55eb23ca49f4ff5b4cd879e99fbbba230ee49b221c31  data/Europe_6_Portfolios_ME_BE-ME_Daily_CSV.zip
48ee005db922b826b56e3c5c87deeaa95abb641856357ae6f89dd836cffa9cd7  data/Japan_6_Portfolios_ME_BE-ME_Daily_CSV.zip
157b3f5d686c2f746f20f32c8447442f7f41eb4f890a0a049f778ff23c962538  data/Asia_Pacific_ex_Japan_6_Portfolios_ME_BE-ME_Daily_CSV.zip
00b63fadcfdbba8e23b8afc79e9dacd01048c5c589c9261ab015e9acc46bae64  data/North_America_6_Portfolios_ME_BE-ME_Daily_CSV.zip
af8620e55b6d0d820d1085427367a362e09e8c07bf3ae2fde44f9d3e0e878f86  data/ECB_eurofxref-hist.zip
```

</details>

## Replication

Run the commands from the repository root with the virtual environment active and the data in place. Eight workers match the recorded run. Adjust `--workers` for your CPU.

### Original study

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python code/study.py --workers 8 &&
  python code/phase.py &&
  python code/diagnostics.py &&
  python code/figures.py
```

### Additional analyses

These commands reproduce the matched horizon comparisons, dependence-aware inference, filtered ES, controlled path simulations, and exact diagnostics. Running the original study first enables cross-checks against its decision tables. [Experiment protocol](REVIEW_DESIGN.md)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python code/review_empirical.py --workers 8 &&
  python code/review_simulation.py --workers 8 --replications 4000 &&
  python code/review_exact.py --workers 8 &&
  python code/review_summaries.py
```

The runtime benchmark measures one process at a time. To regenerate continuous weights and threshold bounds alone, run `python code/review_exact.py --workers 8 --only theory`.

## Output guide

| Analysis | Generated files | Entry point |
| --- | --- | --- |
| Equity and currency episode audits | `results/decisions.csv.gz`, `results/fx_decisions.csv.gz` | [`study.py`](code/study.py), [`scan.cpp`](code/scan.cpp) |
| Disjoint histories and candidate-menu checks | `results/disjoint_formation.csv`, `results/menu_size.csv`, `results/matched_deletions.csv` | [`phase.py`](code/phase.py), [`diagnostics.py`](code/diagnostics.py) |
| Matched horizon inference and alternative ES | `results/review/inference.csv`, `results/review/filtered_inference.csv` | [`review_empirical.py`](code/review_empirical.py), [`review_summaries.py`](code/review_summaries.py) |
| Overlap, state persistence, and known population rankings | `results/review/simulation_contrasts.csv`, `results/review/simulation_predictions.csv` | [`review_simulation.py`](code/review_simulation.py) |
| Continuous weights, threshold bounds, and runtime | `results/review/continuous_summary.csv`, `results/review/computational_benchmark.csv` | [`review_exact.py`](code/review_exact.py), [`review_exact.cpp`](code/review_exact.cpp) |
| Replication plots | PDF files under `figures/` | [`figures.py`](code/figures.py) |

`results/run.json` records input digests, sample dates, library versions, and the original seed. The JSON run manifests in `results/review/` record seeds, settings, and verification counts for the reviewer analyses. The manuscript cites the pinned [replication code revision](https://github.com/TheNeuroneLab/WDO/tree/3705f9e01f99b3863c8da9addfa1d0bd69f670fa).

[french]: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
[ecb]: https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html
