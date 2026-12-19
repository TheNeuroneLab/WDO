# WDO

Replication code for *When Does One Market Episode Reverse an Expected Shortfall Ranking?* The audit scans contiguous market episodes and recomputes expected shortfall for all candidate portfolios using the same affected dates.

## Setup

Install Python, `curl`, and a C++17 compiler on macOS or Linux. Set `CXX` if the compiler command differs from `c++`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Input data

Place the six ZIP archives in `data/`. The public download links serve the current source vintages. Run the study with the original archives identified by the checksums below to reproduce the manuscript's input data exactly. The study caps the sample at December 31, 2025.

```sh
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
    do curl --fail --location "$french_url/$archive" --output "data/$archive"
  done
  curl --fail --location https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip \
    --output data/ECB_eurofxref-hist.zip
)
```

<details>
<summary>SHA-256 checksums for the study archives</summary>

```text
0c26ec29d943a559afe70205947e7053ab5d97687c808dea7da5fb0958c76d08  data/12_Industry_Portfolios_daily_CSV.zip
9cd2650621d4b705a23c55eb23ca49f4ff5b4cd879e99fbbba230ee49b221c31  data/Europe_6_Portfolios_ME_BE-ME_Daily_CSV.zip
48ee005db922b826b56e3c5c87deeaa95abb641856357ae6f89dd836cffa9cd7  data/Japan_6_Portfolios_ME_BE-ME_Daily_CSV.zip
157b3f5d686c2f746f20f32c8447442f7f41eb4f890a0a049f778ff23c962538  data/Asia_Pacific_ex_Japan_6_Portfolios_ME_BE-ME_Daily_CSV.zip
00b63fadcfdbba8e23b8afc79e9dacd01048c5c589c9261ab015e9acc46bae64  data/North_America_6_Portfolios_ME_BE-ME_Daily_CSV.zip
af8620e55b6d0d820d1085427367a362e09e8c07bf3ae2fde44f9d3e0e878f86  data/ECB_eurofxref-hist.zip
```

</details>

## Run the study

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python code/study.py --workers 8
python code/phase.py
python code/diagnostics.py
python code/figures.py
```

- `study.py` builds the C++ scan, checks it against direct re-sorting, and runs the empirical audits, permutations, and simulations.
- `phase.py` checks disjoint return paths and disjoint formation histories.
- `diagnostics.py` checks candidate subset counts, matched scenario counts, and episode protection and separation.
- `figures.py` creates plots from the computed results.

The scripts write numerical outputs to `results/` and plots to `figures/`. To check the native scan without downloading data, run `python code/study.py --verify-only`.
