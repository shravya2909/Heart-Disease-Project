# Heart Disease Prediction

Can routine clinical measurements tell us whether a patient has heart disease? This project compares four machine-learning models on the classic Cleveland heart-disease dataset, and focuses on measuring them **fairly**, with repeated cross-validation rather than a single lucky split.

> **Educational project, not medical advice.** The models were trained on 303 patients from one hospital in the 1980s. Do not use them to assess anyone's health.

## The data

The [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (Cleveland subset): 303 patients, 13 measurements each (age, sex, chest-pain type, resting blood pressure, cholesterol, maximum heart rate during exercise, and so on). The original diagnosis runs from 0 to 4; here it is turned into a yes/no question: **0 = no heart disease, 1 = heart disease**.

Six patients have a missing value. They are kept and the gaps are filled in during training, rather than the patients being thrown away.

Citation: Janosi, A., Steinbrunn, W., Pfisterer, M., and Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

## Models compared

- Logistic regression
- Support vector machine
- Random forest
- XGBoost (optional; skipped if not installed)

## How the models are judged

| Choice | Why |
|---|---|
| **5-fold cross-validation, repeated 10 times** (50 train/test splits) | With only 303 patients, a single test set of about 60 is tiny: one patient moves accuracy by 1.7 points. Averaging 50 splits gives a steadier answer and a measure of the spread. |
| **Accuracy and ROC AUC** | AUC measures how well a model *ranks* sick patients above healthy ones, whatever threshold is used. |
| **Sensitivity (recall) and precision** | For a screening question, missing a sick patient is costlier than a false alarm, so sensitivity is reported separately. |
| **Preprocessing inside each fold** | Scaling and filling in missing values are learned from the training patients only, so nothing from the test patients leaks in. |
| **Category codes are one-hot encoded** | Chest-pain type "4" is not twice "2". It is a label, so each category gets its own column. |

## Run it

```bash
pip install -r requirements.txt
python -m heart_disease.evaluate
```

The first run downloads the data file to `data/`. Or point it at a copy you already have: `--data path/to/processed.cleveland.data`. It prints a comparison table and writes the files below to `docs/`:

| File | What it shows |
|---|---|
| `model_comparison.csv` / `.png` | Accuracy, ROC AUC, sensitivity and precision for each model, with spread |
| `single_split_spread.csv` | How much accuracy swings between 20 different single 80/20 splits |
| `best_model.png` | ROC curve and confusion matrix of the best model on held-out predictions |
| `feature_importance.png` | Which measurements the logistic regression relies on |

Run the tests with `python -m pytest tests`. They use a small made-up table with the same columns, so they check the code runs correctly, not the medical question.

## Results

Repeated stratified 5-fold cross-validation, 10 repeats (50 train/test splits) on the 303-patient UCI Cleveland data, mean and standard deviation across splits. All preprocessing happens inside each fold.

| Model | Accuracy | ROC AUC | Sensitivity | Precision |
|---|---|---|---|---|
| Logistic regression | 0.838 ± 0.040 | 0.910 ± 0.032 | 0.785 | 0.853 |
| Random forest | 0.819 ± 0.051 | 0.904 ± 0.035 | 0.774 | 0.826 |
| Support vector machine | 0.834 ± 0.039 | 0.899 ± 0.034 | 0.776 | 0.854 |
| XGBoost | 0.813 ± 0.043 | 0.886 ± 0.034 | 0.769 | 0.818 |

![Model comparison](docs/model_comparison.png)

**What this says:** the models are close. Logistic regression comes out nominally ahead, but its lead over the SVM and random forest is smaller than the split-to-split spread, so no model is clearly best. The earlier claim of about 90% accuracy came from one lucky split: across 20 different 80/20 splits, single-split accuracy ranged from 0.70 to 0.92 depending on the model and seed (`docs/single_split_spread.csv`). A realistic expectation on this dataset is about 0.82 to 0.84 accuracy, with roughly one in five patients with heart disease missed. This is a small teaching dataset, not a clinical tool.

![Feature importance](docs/feature_importance.png)

For reference, the first version of this project (kept in `notebooks/original_analysis.ipynb`) trained each model once on a single 80/20 split, which left 60 patients for testing:

| Model | Accuracy on that one split |
|---|---|
| Support vector machine | 0.90 |
| Logistic regression | 0.88 |
| Random forest | 0.88 |
| XGBoost | 0.83 |

That notebook concluded that the SVM was best, but the gaps between the top three are one or two patients out of 60, which is well within the noise of a single split. That is the reason the evaluation was rebuilt around repeated cross-validation.

## Project layout

```
heart_disease/data.py       download, load and check the dataset
heart_disease/models.py     the four models, each with its preprocessing inside
heart_disease/evaluate.py   repeated cross-validation, figures
tests/                      tests on made-up data
notebooks/                  the original single-split notebook
docs/                       results and figures
```
