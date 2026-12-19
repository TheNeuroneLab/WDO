# WDO

**Replication package for _When Does One Market Episode Reverse an Expected Shortfall Ranking?_**

How much of a market history supports a portfolio ranking? WDO scans contiguous episodes up to a specified session budget. For each episode, it drops every return path that overlaps the omitted dates and recomputes expected shortfall (ES) for each candidate on the surviving paths. The audit identifies the shortest episode that reverses the minimum-ES choice and the largest ES advantage a challenger can attain.

[Quick start](#quick-start) · [Data](#data) · [Full replication](#full-replication) · [Outputs](#outputs) · [Reviewer experiments](#reviewer-experiments)

## Quick start

Use macOS or Linux with Git, Python 3, `curl`, and a C++17 compiler. The build uses `c++` by default. Set `CXX` to select a different compiler.

```bash
git clone https://github.com/TheNeuroneLab/WDO.git
cd WDO
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/study.py --verify-only
```

The verification step builds the native scan and checks both unweighted and weighted episode scores against direct calculations. It runs without market data.

## Data

Place the six ZIP archives in `data/`. The study uses observations through December 31, 2025.

| Provider | Inputs |
| --- | --- |
| [Kenneth R. French Data Library][french] | Five daily equity return panels covering U.S. industries and size/book-to-market portfolios for Europe, Japan, Asia Pacific ex Japan, and North America |
| [European Central Bank][ecb] | Historical euro reference rates for the foreign-exchange replication |

> [!IMPORTANT]
> The download commands fetch the current provider archives. To match the manuscript inputs exactly, use archives whose SHA-256 checksums match the study values below.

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

## Full replication

With the virtual environment active and the data in place, run these steps from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python code/study.py --workers 8 &&
  python code/phase.py &&
  python code/diagnostics.py &&
  python code/figures.py
```

> [!TIP]
> Adjust `--workers` for your CPU when running the main study. Keep the default 199 permutations per window and 10,000 replications per model to match the study settings.

| Entry point | What it runs |
| --- | --- |
| [`study.py`](code/study.py) | Builds and verifies the [C++ scan](code/scan.cpp), then runs the equity and FX audits, chronology permutations, simulations, and episode reweighting |
| [`phase.py`](code/phase.py) | Checks disjoint return paths and disjoint formation histories |
| [`diagnostics.py`](code/diagnostics.py) | Evaluates candidate subsets, matched deletions, and episode protection and separation |
| [`figures.py`](code/figures.py) | Rebuilds the budget, chronology, and March 2020 plots from the numerical outputs |

## Outputs

| Location | Contents |
| --- | --- |
| `results/` | Decision-level audits, chronology tests, simulations, and robustness tables |
| `results/run.json` | Input checksums, sample coverage, software versions, seed, and scan verification counts |
| `results/diagnostics_run.json` | Diagnostic verification and output counts |
| `figures/` | Three PDF plots generated from the study outputs |

## Reviewer experiments

The [experiment protocol](REVIEW_DESIGN.md) describes the matched horizon comparison, time-series inference, controlled simulations, prospective evaluation, and computational benchmarks. Run the scripts after completing the original replication if you want to cross-check the new calculations against the original tables.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python code/review_empirical.py --workers 8 &&
  python code/review_simulation.py --workers 8 --replications 4000 &&
  python code/review_exact.py --workers 8 &&
  python code/review_summaries.py
```

The reviewer experiments write their tables and run metadata to `results/review/`. The exact benchmark measures one process at a time. Source archives remain with their providers. The data section records the SHA-256 checksums for the study vintages.

[french]: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
[ecb]: https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html
