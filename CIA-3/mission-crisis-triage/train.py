"""Trains the final model from the notebook and saves it for the demo page.

The notebook compares four models and picks the stacking ensemble. This script
repeats only that last step, with the settings the notebook's search chose, and
writes the fitted model to demo/model/ in a form a browser can read.

    pip install -r requirements.txt
    python train.py
"""
import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

HERE = Path(__file__).parent
SEED = 42
CLASSES = ["Critical", "High", "Low"]
GENRES = ["direct", "news", "social"]
NUMERIC = ["word_count", "avg_word_len", "exclaim_count", "digit_count", "urgency_word_count"]

# Chosen by the randomised searches in the notebook.
RF_PARAMS = {"n_estimators": 250, "min_samples_leaf": 1, "max_depth": 25}
XGB_PARAMS = {"n_estimators": 250, "max_depth": 4, "learning_rate": 0.2}

CRITICAL = ["search_and_rescue", "medical_help", "medical_products", "security", "fire",
            "earthquake", "missing_people"]
# Everything else that marks a message as aid-related. "offer" is left out on purpose.
HIGH = ["request", "aid_related", "water", "food", "shelter", "clothing", "money", "refugees",
        "death", "other_aid", "infrastructure_related", "transport", "buildings", "electricity",
        "tools", "hospitals", "shops", "aid_centers", "other_infrastructure", "weather_related",
        "floods", "storm", "cold", "other_weather", "direct_report", "military"]
URGENCY_WORDS = ["help", "trapped", "urgent", "dying", "emergency", "sos", "rescue", "injured",
                 "flood", "fire", "collapsed", "stranded"]


def clean_text(text):
    text = re.sub(r"http\S+|www\S+", " ", text.lower())
    return re.sub(r"\s+", " ", re.sub(r"[^a-z\s]", " ", text)).strip()


def numeric_features(message):
    words = clean_text(message).split()
    return [len(words), float(np.mean([len(w) for w in words])) if words else 0.0,
            message.count("!"), len(re.findall(r"\d", message)),
            sum(w in URGENCY_WORDS for w in words)]


def assign_priority(labels):
    if labels["related"] == 0:
        return "Low"
    if any(labels[c] == 1 for c in CRITICAL):
        return "Critical"
    return "High" if any(labels[c] == 1 for c in HIGH) else "Low"


def load_messages(folder=HERE / "data"):
    """Returns the cleaned messages with their genre and priority."""
    df = pd.read_csv(folder / "disaster_messages.csv").merge(
        pd.read_csv(folder / "disaster_categories.csv"), on="id")
    labels = df["categories"].str.split(";", expand=True)
    labels.columns = [name.split("-")[0] for name in labels.iloc[0]]
    labels = labels.apply(lambda column: column.str.split("-").str[1].astype(int))
    df = pd.concat([df[["message", "genre"]], labels], axis=1)
    df = df[df["related"] != 2]  # 2 has no defined meaning in this dataset
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["message"] != ""].drop_duplicates(subset=["message"]).reset_index(drop=True)
    df["priority"] = [assign_priority(row) for row in df.to_dict("records")]
    return df[["message", "genre", "priority"]]


def split(df):
    """The notebook's 70/15/15 split. The validation part is not used here."""
    y = df["priority"].map(CLASSES.index).to_numpy()
    train, rest = train_test_split(df.index, test_size=0.30, stratify=y, random_state=SEED)
    _, test = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SEED)
    return df.loc[train], df.loc[test], y[train], y[test]


class Features:
    def __init__(self):
        self.tfidf = TfidfVectorizer(max_features=1200, min_df=5, stop_words="english")
        self.scaler = StandardScaler()

    def matrix(self, df, fit=False):
        texts = [clean_text(m) for m in df["message"]]
        numbers = np.array([numeric_features(m) for m in df["message"]], dtype=float)
        step = "fit_transform" if fit else "transform"
        genres = np.array([[float(g == name) for name in GENRES] for g in df["genre"]])
        return sparse.hstack([getattr(self.tfidf, step)(texts),
                              sparse.csr_matrix(getattr(self.scaler, step)(numbers)),
                              sparse.csr_matrix(genres)]).tocsr()


def build_model():
    return StackingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(**RF_PARAMS, class_weight="balanced", random_state=SEED, n_jobs=-1)),
            ("xgb", XGBClassifier(**XGB_PARAMS, objective="multi:softprob", eval_metric="mlogloss",
                                  tree_method="hist", random_state=SEED, n_jobs=-1)),
            ("logreg", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
        ],
        final_estimator=LogisticRegression(max_iter=2000, random_state=SEED),
        cv=3,
    )


def evaluate(y, probabilities):
    predicted = probabilities.argmax(axis=1)
    recall = recall_score(y, predicted, average=None)
    return {
        "test_messages": len(y),
        "accuracy": round(accuracy_score(y, predicted), 4),
        "macro_f1": round(f1_score(y, predicted, average="macro"), 4),
        "roc_auc": round(roc_auc_score(y, probabilities, multi_class="ovr"), 4),
        "recall": {name: round(value, 4) for name, value in zip(CLASSES, recall.tolist())},
        "confusion": confusion_matrix(y, predicted).tolist(),
    }


def rounded_down(values):
    """Thresholds as float32, never above the original, so "x <= threshold" keeps its answer."""
    small = values.astype(np.float32)
    return np.where(small > values, np.nextafter(small, np.float32(-np.inf)), small).astype(np.float32)


def forest_nodes(forest):
    """Flattens a random forest. A leaf's `value` is a row number in the leaf table."""
    parts, starts, leaves, start = [], [], [], 0
    for tree in (e.tree_ for e in forest.estimators_):
        leaf = tree.children_left < 0
        shares = tree.value[:, 0, :] / tree.value[:, 0, :].sum(axis=1, keepdims=True)
        value = rounded_down(tree.threshold)
        value[leaf] = np.arange(leaf.sum()) + sum(map(len, leaves))
        leaves.append(shares[leaf])
        parts.append((np.where(leaf, -1, tree.feature), value, tree.children_left + start, tree.children_right + start))
        starts.append(start)
        start += tree.node_count
    # Many leaves are the same, so each different one is stored once.
    table, row = np.unique(np.concatenate(leaves).astype(np.float32), axis=0, return_inverse=True)
    feature, value, left, right = map(np.concatenate, zip(*parts))
    value[feature < 0] = row.ravel()[value[feature < 0].astype(int)]
    return (feature, value, left, right, np.zeros(len(feature))), starts, table


def booster_nodes(model):
    """Flattens the XGBoost trees. Zeros count as missing, so each node says where those go."""
    learner = json.loads(model.get_booster().save_raw("json"))["learner"]
    parts, starts, start = [], [], 0
    for tree in learner["gradient_booster"]["model"]["trees"]:
        left, right = np.array(tree["left_children"]), np.array(tree["right_children"])
        parts.append((np.where(left < 0, -1, tree["split_indices"]), np.array(tree["split_conditions"]),
                      left + start, right + start, np.array(tree["default_left"])))
        starts.append(start)
        start += len(left)
    base = np.atleast_1d(json.loads(learner["learner_model_param"]["base_score"])).astype(float)
    return tuple(map(np.concatenate, zip(*parts))), starts, np.broadcast_to(base, 3).tolist()


def pack(nodes):
    feature, value, left, right, default_left = nodes
    return b"".join([value.astype("<f4").tobytes(), np.maximum(left, 0).astype("<u4").tobytes(),
                     np.maximum(right, 0).astype("<u4").tobytes(), feature.astype("<i2").tobytes(),
                     default_left.astype("u1").tobytes()])


def save(features, model, report, folder):
    folder.mkdir(parents=True, exist_ok=True)
    rf_nodes, rf_starts, rf_leaves = forest_nodes(model.named_estimators_["rf"])
    xgb_nodes, xgb_starts, xgb_base = booster_nodes(model.named_estimators_["xgb"])
    linear, final = model.named_estimators_["logreg"], model.final_estimator_
    trees = pack(rf_nodes) + pack(xgb_nodes) + rf_leaves.astype("<f4").tobytes()
    (folder / "trees.bin.gz").write_bytes(gzip.compress(trees, 9, mtime=0))
    vocabulary = {word: int(i) for word, i in sorted(features.tfidf.vocabulary_.items())}
    (folder / "model.json").write_text(json.dumps({
        "classes": CLASSES, "genres": GENRES, "urgencyWords": URGENCY_WORDS,
        "vocabulary": vocabulary, "idf": features.tfidf.idf_.tolist(),
        "mean": features.scaler.mean_.tolist(), "scale": features.scaler.scale_.tolist(),
        "rf": {"nodes": len(rf_nodes[0]), "starts": rf_starts, "leaves": len(rf_leaves)},
        "xgb": {"nodes": len(xgb_nodes[0]), "starts": xgb_starts, "base": xgb_base},
        "linear": {"weights": linear.coef_.tolist(), "bias": linear.intercept_.tolist()},
        "final": {"weights": final.coef_.tolist(), "bias": final.intercept_.tolist()},
    }, separators=(",", ":")), encoding="utf-8", newline="\n")
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="train again and compare with the saved results, without saving")
    check = parser.parse_args().check

    train, test, y_train, y_test = split(load_messages())
    features = Features()
    model = build_model().fit(features.matrix(train, fit=True), y_train)
    probabilities = model.predict_proba(features.matrix(test))
    report = evaluate(y_test, probabilities)
    print(json.dumps(report, indent=2))

    if check:
        saved = json.loads((HERE / "demo/model/report.json").read_text(encoding="utf-8"))
        pairs = [(saved[k], report[k]) for k in ("accuracy", "macro_f1", "roc_auc")]
        pairs += [(saved["recall"][c], report["recall"][c]) for c in CLASSES]
        if any(abs(a - b) > 0.015 for a, b in pairs):
            raise SystemExit("The new results differ from demo/model/report.json by more than 0.015.")
        print("The saved results can be reproduced.")
        return

    save(features, model, report, HERE / "demo/model")
    # What this model says about every test message, to compare the browser version with.
    expected = [[message, genre, int(answer), *np.round(p, 6).tolist()] for message, genre, answer, p
                in zip(test["message"], test["genre"], y_test, probabilities)]
    (HERE / "tests").mkdir(exist_ok=True)
    (HERE / "tests/expected.json").write_text(
        "[\n" + ",\n".join(json.dumps(row, ensure_ascii=False) for row in expected) + "\n]\n",
        encoding="utf-8", newline="\n")
    print("Saved the model to demo/model/.")


if __name__ == "__main__":
    main()
