# Mission Crisis — Disaster Message Triage
### ML for Social Good Ensemble Challenge (CIA 3, MCA 521-4 Machine Learning)

An end-to-end ensemble ML pipeline that classifies incoming disaster messages into
**Critical / High / Low** priority, so relief coordinators can route limited responder
capacity to the most life-threatening requests first.

**[Try the demo](https://arpan7125.github.io/AIML/)** — it runs in your browser, so what you type is not sent anywhere.

![The demo rating a message as critical](figures/demo.png)

> **Not for real emergencies.** On the test messages it missed 41% of the critical ones. It rates
> "He is bleeding badly and we cannot stop it" as Low, and "I read a book about the 1906
> earthquake" as Critical. Both examples are on the demo page.

## Files in this submission

| File | Purpose |
|---|---|
| `Mission_Crisis_Disaster_Triage.ipynb` | Main notebook — full pipeline, already executed with real outputs |
| `train.py` | Trains the winning model again and saves it for the demo |
| `demo/` | The demo page, with the saved model in `demo/model/` |
| `tests/` | Tests for the data preparation, the saved model and the page |
| `pipeline.py` | Same pipeline as a plain script (jupytext "percent" format — every `# %%` is one notebook cell) |
| `data/disaster_messages.csv`, `data/disaster_categories.csv` | Raw dataset (see citation below) |
| `figures/` | Saved EDA, model-comparison, confusion-matrix, and SHAP plots |
| `results_comparison.csv` | Final metric table for all four models on the held-out test set |
| `model_summary.json` | Machine-readable run summary (best model, split sizes, class balance) |
| `ethics_statement.md` | Standalone copy of the responsible-use / ethics discussion |
| `video_pitch_script.md` | Timed script/storyboard for the required 3-minute pitch video |

## Dataset

**Disaster Response Messages** — real messages sent during actual disaster events (the
corpus is heavily weighted toward the 2010 Haiti earthquake response), originally labelled
by **Figure Eight / Appen** and distributed for the Udacity Data Science Nanodegree.

- Public mirror used here: `disaster_messages.csv` + `disaster_categories.csv`
  (also distributed on Kaggle as *"Disaster Response Messages"*).
- **Citation:** Figure Eight / Appen, *Multilingual Disaster Response Messages*, originally
  released via Figure Eight and distributed through Kaggle / the Udacity Data Science
  Nanodegree, 2018.
- ~26,000 rows, 36 binary aid-category labels + `genre` (direct / news / social) per message.
- No personally identifiable or confidential data was added; this is the public research
  release as-is.

## How the priority label was built

The dataset doesn't ship a single "priority" column, so one was engineered from the 36 aid
categories using a fixed, domain-informed (not learned) rule — see Section 3.4 of the
notebook for the exact category lists:

- **Critical** — any life-threat category fires (search & rescue, medical help, security,
  fire, earthquake, missing people).
- **High** — related to the disaster and requests aid, but not immediately life-threatening
  (water, food, shelter, infrastructure, weather, etc.).
- **Low** — unrelated / purely informational.

## Reproducing this run

```bash
pip install --break-system-packages pandas scikit-learn xgboost shap matplotlib seaborn \
    jupytext nbconvert nbformat ipykernel

# option A — run as a script
python3 pipeline.py

# option B — run as a notebook
jupytext --to notebook pipeline.py -o Mission_Crisis_Disaster_Triage.ipynb
jupyter nbconvert --to notebook --execute --inplace Mission_Crisis_Disaster_Triage.ipynb
```

Random seed is fixed (`RANDOM_STATE = 42`) throughout for reproducibility. Note on search
budget: `RandomizedSearchCV` grids are deliberately small (2-fold, 3 candidates) so the whole
pipeline finishes in a few minutes on modest hardware; widen `rf_param_dist` /
`xgb_param_dist` in Section 4 for a more exhaustive search if you have more compute.

## The saved model and its tests

```bash
pip install -r requirements.txt
python train.py            # trains the model and saves it (about a minute)
python train.py --check    # trains it again and compares with the saved results
python -m pytest tests
node --test tests/triage.test.js
```

`train.py` repeats only the notebook's winning model, with the settings its search chose, and gets
the same accuracy and macro-F1. The critical recall is 0.590 against the notebook's 0.588, because
library versions differ. The JavaScript test runs the browser version on all 3,898 test messages
and checks that it gives the same probabilities as Python. GitHub runs all of this before it
publishes the page.

The dataset has no priority labels, so the scores say how well the model copies the rule above, not
how well it matches a responder's judgement.

## Headline results (held-out test set, never touched during tuning)

| Model | Accuracy | F1 (macro) | ROC-AUC (OvR, macro) | Critical-class recall |
|---|---|---|---|---|
| Baseline — Decision Tree | 0.621 | 0.606 | 0.754 | 0.465 |
| Bagging — Random Forest | 0.687 | 0.681 | 0.832 | 0.589 |
| Boosting — XGBoost | 0.709 | 0.701 | 0.854 | 0.609 |
| **Stacking (RF + XGB + LogReg)** | **0.724** | **0.714** | **0.861** | 0.588 |

The stacking ensemble wins on macro-F1 and ROC-AUC (+17.9% relative macro-F1 over baseline);
XGBoost alone has the single best Critical-class recall. Both numbers are reported explicitly
because, for this use case, missing a Critical message is the costlier error — see
`ethics_statement.md`.
