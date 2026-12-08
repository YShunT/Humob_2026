<div align="center">

<h1>HuMob Challenge 2026</h1>

**Human Mobility OD Matrix Prediction after the 2024 Noto Peninsula Earthquake**

[![Paper Page](https://img.shields.io/badge/Paper_Page-ACM_DL-0085CA?style=for-the-badge)](https://dl.acm.org/doi/10.1145/3849738.3858660)
[![Competition Page](https://img.shields.io/badge/Competition_Page-HuMob_2026-2E8B57?style=for-the-badge)](https://takayabe0505.github.io/humob-2026/)

🔥 *A benchmark challenge for predicting how human mobility recovered after the 2024 Noto Peninsula Earthquake using origin-destination matrix prediction.*

<table>
  <tr>
    <td align="center" width="170">🏆 <b>Final Rank</b></td>
    <td align="center" width="170"><b>Combined NRMSE</b></td>
    <td align="center" width="170">Diagonal NRMSE</td>
    <td align="center" width="170">Off-diagonal NRMSE</td>
  </tr>
  <tr>
    <td align="center"><h3>5th</h3></td>
    <td align="center"><h3>0.2103</h3></td>
    <td align="center"><h3>0.0925</h3></td>
    <td align="center"><h3>0.3281</h3></td>
  </tr>
</table>

Team `033_ycu_ai_lab` · **5th of 80 teams (Prize Winner)** · **7.0% improvement** over the official baseline score of 0.2261

</div>

## Results

### Final Ranking (Top 5 Teams)

Official scores on the 58-day test period.

| Rank | Team | Diagonal NRMSE | Off-diagonal NRMSE | Combined NRMSE |
|---:|---|---:|---:|---:|
| 1 | 044_ai4all | 0.0910 | 0.3273 | **0.2091** |
| 2 | 076_umob | 0.0912 | 0.3284 | 0.2098 |
| 3 | 066_geomobility_lab | 0.0953 | **0.3246** | 0.2099 |
| 4 | 058_musta | **0.0896** | 0.3303 | 0.2100 |
| **5** | **033_ycu_ai_lab (ours)** | **0.0925** | **0.3281** | **0.2103** |


### Comparison with Baselines

The official baselines are constant predictions: the OD is averaged per pair over a given period, and the same matrix is output for all 58 test days.

| Prediction | Diagonal NRMSE | Off-diagonal NRMSE | Combined NRMSE |
|---|---:|---:|---:|
| Baseline 2: Nov–Dec 2023 mean (pre-earthquake, 54 days) | 0.1876 | 0.3725 | 0.2800 |
| Baseline 1: April 2024 mean (post-earthquake, 28 days) | 0.1074 | 0.3449 | 0.2261 |
| **Our model** | **0.0925** (−13.9%) | **0.3281** (−4.9%) | **0.2103** (−7.0%) |

Values in parentheses are the relative change from Baseline 1.


## Competition Overview

HuMob Challenge 2026 is a human mobility prediction competition organized by New York University and LY Corporation.
After the Noto Peninsula Earthquake on January 1, 2024, the task is to predict people's movements in February–March 2024, where data is missing, from the observations before and after.

| Item | Description |
|---|---|
| Target | Daily OD matrices (number of people moving from origin cell → destination cell) in the target area of Noto / Ishikawa |
| Data | Number of people moving between grid cells of about 2 km × 2 km, represented as a sparse OD dictionary per date |
| Training period | 2023-11-01 – 2024-01-31, 2024-04-01 – 2024-10-31 |
| Test period | 58 days of 2024-02-01 – 2024-03-31, excluding 2 missing days |
| Evaluation area | 1,476 grid cells with `x=30–70`, `y=35–70` (northern Noto Peninsula) |
| External data | Public information such as news, government documents, and weather is allowed. Other human mobility datasets are not allowed |

### Evaluation Metric: Combined NRMSE

The amount staying within the same cell (diagonal) and the amount moving between cells (off-diagonal) are evaluated separately.
The RMSE is computed for each day and averaged over the period, normalized by a fixed constant for each component, and the two are then simply averaged.

$$
\mathrm{Combined\ NRMSE} = \frac{1}{2}\left( \frac{\overline{\mathrm{RMSE}}_{\mathrm{diag}}}{c_{\mathrm{diag}}} + \frac{\overline{\mathrm{RMSE}}_{\mathrm{off}}}{c_{\mathrm{off}}} \right)
$$

Diagonal values are far larger than off-diagonal ones, but normalization gives both the same weight.
As a result, the prediction of between-cell movements, which are small in volume, accounts for about 80% of the score.

## Approach

The basic idea is to **connect the observations before and after the missing two months as a smooth change in level, and correct it with day of week, evacuation status, and so on**.

| Component | Method |
|---|---|
| Diagonal (staying within a cell) | Per-cell level trajectory + day of week / New Year holidays + external features (evacuee rate, water outage rate, precipitation) |
| Off-diagonal, origin side | Total outflow of the origin cell × allocation ratio to destinations |
| Off-diagonal, destination side | Total inflow of the destination cell × allocation ratio from origins |
| Final off-diagonal value | 1:1 average of the origin side and the destination side |

- **The level trajectory** is estimated with a state-space model (Kalman filter + RTS smoother) and interpolated from the observations before and after the missing period. The state is reset on the day of the earthquake.
- **The effects of day of week and external features** are estimated with ridge regression, updated alternately with the state-space model via EM.
- **The off-diagonal is decomposed into "total × allocation."** Individual ODs are sparse and unstable, but splitting them into per-cell totals and allocation ratios makes each of them stable to estimate.
- External features were built from Ishikawa Prefecture's damage reports (number of evacuees, households without water, shelters) and Japan Meteorological Agency observations (precipitation, snow depth).


## Experiments

For local validation, we used 14 days surrounding the test period (2024-01-25 – 01-31, 2024-04-01 – 04-07).
The values in the table are the Combined NRMSE on these 14 days.

| ID | Summary | Overall | Late Jan | Early Apr |
|---|---|---:|---:|---:|
| EXP00 | Linear interpolation between the observed days at both ends of the missing period | 0.2737 | 0.2748 | 0.2726 |
| EXP01 | Interpolation from the two points before and after on the same day of week | 0.2594 | 0.2619 | 0.2568 |
| EXP02 | Combination of OD occurrence probability and representative values | 0.2207 | 0.2318 | 0.2096 |
| EXP03 | State-space model + total × allocation + external features (evacuation, water outage, weather) | 0.2012 | 0.2060 | 0.1964 |
| **[FINAL](experiments_final/report.md)** | Estimate the off-diagonal of EXP03 from both the origin and destination sides and average them 1:1 | **0.2008** | **0.2056** | **0.1960** |

![Combined NRMSE across experiments](experiments_final/figures/score_history.png)
