# Predicting Aircraft Damage from Bird Strikes Using Artificial Neural Networks

COM4573 Artificial Neural Networks, semester project, Fall 2026–2027.
Onur Yiğit Kocatürk

The project predicts whether a reported bird strike damaged the aircraft (binary
classification). It compares two neural networks with a Random Forest on the same
data splits.

| Model | Description |
|---|---|
| MLP-A | 1 hidden layer, 32 ReLU units |
| MLP-B | 2 hidden layers, 64 and 32 ReLU units, dropout 0.3 |
| Random Forest | 300 trees, balanced class weights |

## Main results

Stratified test split, feature set B. MLP values are means over 3 seeds.

| Model | PR-AUC | ROC-AUC | Macro-F1 | Precision | Recall |
|---|---|---|---|---|---|
| Random Forest | 0.445 | 0.843 | 0.701 | 0.451 | 0.464 |
| MLP-A | 0.448 | 0.848 | 0.700 | 0.454 | 0.455 |
| MLP-B | 0.450 | 0.848 | 0.700 | 0.443 | 0.475 |

- The PR-AUC chance level is 0.091, the share of damaging strikes in the test split.
- The deeper network gives no clear gain over MLP-A. A linear model reaches 0.417
  (5 seeds), so one hidden layer is useful.
- Without wildlife information (feature set A), MLP-B falls to 0.281.
- When trained on 1990–2018 and tested on 2022–2026, MLP-B falls to 0.372.

## Setup

The results were produced with Python 3.9 on macOS (Apple silicon), on the CPU.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**Data.** The raw data is not part of the code. Download the public export of the
[FAA Wildlife Strike Database](https://wildlife.faa.gov/search) as an Excel file and
save it in the project folder as `Public 2.xlsx`. The results use an export with
362,873 reports, with incidents up to 4 December 2026. The database is updated
continuously, so a newer export gives slightly different numbers.

## Running

Run the scripts from the project folder, in this order.

| Command | What it does | Output |
|---|---|---|
| `.venv/bin/python src/01_convert_to_parquet.py` | Converts the Excel file to parquet | `data/strikes.parquet` |
| `.venv/bin/python src/02_check_data.py` | Checks the population, splits and preprocessing | Printed summary |
| `.venv/bin/python src/03_random_forest.py` | Trains the Random Forest | `results/rf_*/` |
| `.venv/bin/python src/04_mlp.py` | Trains MLP-A and MLP-B | `results/mlp*/` |
| `.venv/bin/python src/05_compare.py` | Builds the comparison table and chart | `results/comparison.*` |
| `.venv/bin/python src/06_error_analysis.py` | Analyses the errors of MLP-B | `results/error_analysis.*` |

Optional, after the steps above:

| Command | What it does | Output |
|---|---|---|
| `.venv/bin/python src/07_report_figures.py` | Draws the loss and precision-recall curves | `results/fig_*.png` |
| `.venv/bin/python src/08_ieee_figures.py` | Draws the figures of the IEEE report | `report/ieee/figs/` |
| `.venv/bin/python src/09_ann_ablation.py` | Tests depth, width, dropout and training settings (about 10 minutes) | `results/ann_ablation.*` |
| `.venv/bin/python src/10_population_sensitivity.py` | Repeats the comparison on wider study populations | `results/population_sensitivity.*` |

Two modules are shared by all scripts: `src/data.py` (population, features, splits,
preprocessing) and `src/evaluate.py` (metrics, threshold, plots).

## Method

- **Target:** `INDICATED_DAMAGE` (1 = damaged, 0 = not damaged).
- **Study population:** bird strikes with a known aircraft and a recorded damage
  level: 225,767 reports, 9.1% damaged. Script 10 checks the effect of this choice.
- **Feature set A:** flight phase, height, speed, time of day, sky, month, aircraft
  class, aircraft mass, engine type, number of engines.
- **Feature set B:** set A plus species, size and number struck. These are often
  identified only after the strike.
- **Leakage control:** features come from a fixed list, so columns recorded after the
  strike (damage, cost, effect, remarks and others) never reach a model.
- **Preprocessing:** median imputation with missing-value indicators, one-hot encoding
  and scaling, fitted on the training split only.
- **Splits:** stratified 70/15/15, and a chronological split (train 1990–2018,
  validation 2019–2021, test 2022–2026).
- **MLP training:** Adam, learning rate 0.001, batch size 512, class-weighted binary
  cross-entropy, at most 60 epochs, early stopping after 6 epochs without improvement
  in validation loss.
- **Decision threshold:** chosen on the validation split to maximise the F1 score of
  the damage class, then applied unchanged to the test split.
- **Seeds:** 42 for the split and the Random Forest; 0, 1 and 2 for the MLPs; 0 to 4
  for the ablation study.

## Limitations

- Reporting is voluntary and many fields are missing (speed 53%, sky 35%, height 31%).
- The reported damage rate falls over the years, so the decision threshold would need
  regular updates.
- MLP-B misses about 90% of damaging small-bird strikes and flags about 78% of
  undamaged large-bird strikes.

`results/` contains the summary tables and figures. The scripts recreate the per-model
folders.
