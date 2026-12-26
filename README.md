# Combined-Cycle Power Plant — Power Output Prediction

Predicting a power plant's net hourly electrical output from four ambient sensor
readings — and checking the model against turbine thermodynamics, not just accuracy.

**Tools:** Python · pandas · scikit-learn · matplotlib · seaborn

## Problem

A combined-cycle power plant's output changes with the ambient conditions around it.
Using 9,568 hours of real operating data (UCI dataset #294, 2006–2011, full load),
this project predicts **net hourly electrical output (PE, in MW)** from:

- **AT** — ambient temperature (°C)
- **V**  — exhaust vacuum (cm Hg)
- **AP** — ambient pressure (mbar)
- **RH** — relative humidity (%)

## Data & approach

- Loaded the data with `ucimlrepo`; no missing values, so no cleaning was needed.
- Explored feature–target scatter plots and a correlation matrix before modeling.
  Temperature (AT) is the strongest driver of power, with vacuum (V) second.
- Engineered one physics-based feature — **inlet air density** — computed from AT, AP,
  and RH using the ideal gas law plus a water-vapor correction, since gas-turbine power
  is driven by inlet air mass flow.
- Fit a `LinearRegression` baseline, then read its residuals against each input.
  The residuals curve against temperature, so I added a squared temperature term
  (`AT²`), which slightly improved the fit.
- Compared models with **shuffled 5-fold cross-validation** (not a single split), so scores
  reflect performance across the whole dataset rather than one lucky test set:
  - `DummyRegressor` (predicts the mean) — the floor any real model must beat
  - `LinearRegression`
  - `RandomForestRegressor` (200 trees)
- All three use the same five inputs: AT, V, AP, RH, and air density.

## Results

Mean ± standard deviation across the 5 folds:

| Model | RMSE (MW) | R² |
|---|---|---|
| Dummy (mean) | 17.067 ± 0.155 | ~0.00 |
| Linear regression | 4.433 ± 0.061 | 0.9325 ± 0.0029 |
| Random forest | 3.349 ± 0.093 | 0.9614 ± 0.0027 |

Effect of adding the air-density feature (cross-validated RMSE, MW):

| Model | Four raw inputs | With air density |
|---|---|---|
| Linear regression | 4.560 | 4.433 |
| Random forest | 3.323 | 3.349 |

- Air density helped the linear model but not the random forest, whose small change is within
  the fold-to-fold spread. A likely reason is that trees can already capture those interactions
  from the raw inputs. The four-input scores come from an earlier version of the notebook,
  kept in this repo's commit history.
- **Best model:** Random Forest, with cross-validated RMSE ≈ 3.35 MW and R² ≈ 0.961,
  about 24% lower error than linear regression.
- **Most important inputs (random forest):** AT (0.820), air density (0.104), then V (0.049).
  Air density is calculated from AT, AP, and RH, so it overlaps with temperature and this
  ranking should be read with care.
- Adding `AT²` to the linear model lowered its RMSE from 4.394 to 4.302 MW. This was measured on a
  single 80/20 split, so it is not directly comparable with the cross-validated table.

## The physics check

Holding the other inputs at their median and sweeping one at a time:

- **Temperature:** predicted power falls from about 485 MW to 452 MW as air warms to about 22 °C,
  matching gas-turbine behaviour, where colder, denser inlet air raises mass flow and output.
  Above that the curve is flat.
- **Exhaust vacuum:** predicted power falls overall, from about 460 MW to 446 MW, in uneven steps.
  The direction is consistent with the steam cycle.
- **Range check:** predictions on the full dataset span 425.6 – 495.5 MW, against a real range of
  420.3 – 495.8 MW. This is expected, because a random forest averages values it was trained on.

## Limitations & next steps

- Trained only at **full load** — not valid for part-load operation.
- A random forest **can't extrapolate** beyond the temperatures it trained on, so it would be
  unreliable for conditions outside this dataset's range.
- The temperature and pressure sweeps hold air density at its median, although density really
  changes with both. This may contribute to the flat region above 22 °C.
- Assumes the plant's physics stays fixed — equipment aging or fouling would shift real behaviour.
- **Next:** recalculate air density inside each sweep, add prediction intervals for uncertainty, and test on held-out temperature
  extremes to measure how the model degrades outside its training range.

## How to run

```bash
pip install ucimlrepo pandas numpy scikit-learn matplotlib seaborn jupyter
```

Open `ccpp_power_prediction.ipynb` in Jupyter or Google Colab and run it top to bottom.

## Data source

Combined Cycle Power Plant dataset — UCI Machine Learning Repository (id 294):
https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant
