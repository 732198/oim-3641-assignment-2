# OIM 3641 Assignment 2: Automated ML Pipelines and Model Serving

## Business problem

Predict whether a US adult earns more than $50,000 a year from census
attributes (age, education, occupation, hours worked, capital gains, and so
on). A bank or benefits program could use this to triage applications: flag
likely high earners for premium products, or route likely lower earners to
assistance programs. The prediction is a starting point for a human decision,
not a decision by itself, because income depends on factors no census row
captures.

## Dataset

UCI Adult Census Income, downloaded from the UCI Machine Learning Repository:
https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
(also listed at https://archive.ics.uci.edu/dataset/53/adult).

Saved as `data/adult.csv`: 32,561 rows, 13 features plus the binary target
`income` (`<=50K`, 75.9%, and `>50K`, 24.1%). Features: 5 numeric (age,
education-num, capital-gain, capital-loss, hours-per-week) and 8 categorical
(workclass, education, marital-status, occupation, relationship, race, sex,
native-country). Missing values are coded as `?` in workclass (1,836 rows),
occupation (1,843) and native-country (583), and are imputed by the pipelines.

Dropped columns: `fnlwgt` only. It is a census sampling weight, not an
attribute of the person, and it would not be known at prediction time.

## How to run

Requires Python 3.11 (PyCaret only supports 3.9 to 3.11) and uv. From a
fresh clone, in the repo root:

```bash
uv sync
uv run discovery.py
uv run fastapi dev main.py
```

`uv sync` takes several minutes the first time because PyCaret pulls in a
large dependency tree. `discovery.py` runs both workflows, saves the fitted
sklearn pipeline to `model.joblib`, and writes the images and `results.json`.
The API runs at http://127.0.0.1:8000, docs at http://127.0.0.1:8000/docs.
The docs page uses vendored Swagger UI assets in `static/`, so it works with
no CDN access.

## Results

PyCaret `compare_models(n_select=3)`, 5-fold CV on the training split,
`session_id=42`. Top 3 of 13 models compared:

| Model | Accuracy | AUC | F1 |
|---|---|---|---|
| Light Gradient Boosting Machine | 0.8721 | 0.9256 | 0.8682 |
| Gradient Boosting Classifier | 0.8632 | 0.9200 | 0.8564 |
| Ada Boost Classifier | 0.8574 | 0.9129 | 0.8512 |

Four default models were excluded from the comparison: gpc (Gaussian Process
is O(n^3) and never finishes on 32,561 rows), mlp, svm and rbfsvm (each took
10+ minutes per CV run on this data). `fold=5` was used instead of the
default 10 to halve the CV work.

scikit-learn rebuild of the best model (LightGBM), one held-out test set
(30%, stratified, 9,769 rows):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| <=50K | 0.90 | 0.94 | 0.92 | 7,417 |
| >50K | 0.78 | 0.67 | 0.72 | 2,352 |
| Accuracy | | | 0.88 | 9,769 |

## Comparison: PyCaret vs scikit-learn

PyCaret was far more efficient to write and far slower to run. The PyCaret
modeling itself is about 10 lines: `setup()`, `compare_models()` and
`plot_model()` train and compare 13 models, pick the best 3, and draw the
confusion matrix. Rebuilding the same LightGBM model by hand in scikit-learn
took about 60 lines: the train/test split, the `ColumnTransformer` with
imputation, scaling and one-hot encoding, the `Pipeline`, fitting, and the
classification report. But PyCaret took 94.2 seconds while the sklearn
section took 0.5 seconds, because PyCaret trains every model across 5 CV
folds and then refits the top 3 on the full training data, while sklearn
trains one model once. The scores differ for a structural reason: PyCaret
reports averages across CV folds on the training data (LightGBM accuracy
0.8721), while the sklearn report is a single held-out test set (accuracy
0.88). Different data, different averaging, so a small gap is expected and
neither number is wrong. The metric that matters most here is recall on the
`>50K` class, currently 0.67: one in three high earners is missed, and
accuracy hides that because 75.9% of people earn `<=50K`. If this model were
used to find high earners, that miss rate is the number to improve first.

![PyCaret comparison table](images/pycaret_comparison.png)

The table image above was rendered from the actual `compare_models` output
printed by `discovery.py`.

![Confusion matrix](images/confusion_matrix.png)

Confusion matrix for the best PyCaret model (LightGBM), saved by
`plot_model(best, plot="confusion_matrix", save=True)` on PyCaret's internal
30% holdout: 6,973 true `<=50K`, 1,584 true `>50K`, 444 false `>50K`, 768
false `<=50K`.

![FastAPI docs prediction](images/fastapi_docs.png)

Successful prediction through the Swagger UI at `/docs` (Try it out):
HTTP 200 with `{"prediction": "<=50K"}`. The screenshot was taken in a real
headless Chrome session driving the live app.

## Sample API request and response

Request:

```json
POST /predict
{
  "age": 39,
  "workclass": "State-gov",
  "education": "Bachelors",
  "education-num": 13,
  "marital-status": "Never-married",
  "occupation": "Adm-clerical",
  "relationship": "Not-in-family",
  "race": "White",
  "sex": "Male",
  "capital-gain": 2174,
  "capital-loss": 0,
  "hours-per-week": 40,
  "native-country": "United-States"
}
```

Response:

```json
{"prediction": "<=50K"}
```

This input is the first row of the dataset, and its true label is `<=50K`,
so the prediction is correct.

## Prediction experiment

Same person as above, with one change: `capital-gain` raised from 2,174 to
20,000. Everything else identical.

```json
{"prediction": ">50K"}
```

The prediction flips from `<=50K` to `>50K`. That makes sense for the
business problem: large capital gains signal investment income and wealth,
which strongly track total income above $50K. The model is not saying the
gain itself is income; it is using the gain as evidence that this person
sits in the higher income band, which matches how capital gains behave in
the training data.

## AI use

Muse, an AI coding agent, wrote the code in this repo (the PyCaret and
scikit-learn pipelines, the FastAPI app, and the first draft of this README)
from the assignment brief. The student reviewed the plan, chose the dataset,
and will review and run the code before submitting it. The split is that
way because the agent is faster at wiring up boilerplate, while the student
owns the modeling choices and the final check. The agent got several things
wrong and they had to be fixed: it first assumed `compare_models` returns a
single model, but with `n_select=3` it returns a list, which broke the
confusion matrix plot; it assumed the default model list would finish, but
four models hung on 32,561 rows and had to be excluded; and the `/docs`
page first loaded Swagger UI from a CDN the sandbox browser could not
reach, so the assets were vendored into `static/`. Every claim in this
README was checked by running the code: `discovery.py` ran twice end to end
with identical scores, the API was tested with curl and through the live
`/docs` page, and all three screenshots are real outputs, not mockups.

## Repo contents

- `discovery.py`: PyCaret workflow plus hand-built sklearn pipeline
- `main.py`: FastAPI app serving `model.joblib`
- `model.joblib`: fitted sklearn pipeline (preprocessing plus LightGBM),
  takes raw feature values as input
- `data/adult.csv`: the dataset
- `images/`: comparison table, confusion matrix, FastAPI docs screenshot
- `static/`: vendored Swagger UI assets for offline docs
- `scripts/screenshot_docs.py`: helper that drives the live `/docs` page and
  screenshots a real prediction (needs Playwright plus a Chromium binary)
- `pycaret_comparison.csv`, `results.json`: full comparison table and run
  times from the last `discovery.py` run
- `pyproject.toml`, `uv.lock`: dependencies and lockfile
