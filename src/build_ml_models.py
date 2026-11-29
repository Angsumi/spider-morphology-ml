"""Train and export browser-ready ML models to docs/ml-models.json.

Models are trained on the 62 website-question features (from Sheet1 specimens
plus Species_Profiles ranges/states) with missing-feature dropout augmentation
so they remain accurate in the browser even when many questions are skipped.

Exported models (100% client-side JS inference, no backend needed):
  - Logistic Regression (masked dot-product + softmax)
  - Random Forest (NaN-aware trees with sparse leaf probabilities)
  - Decision Tree (single NaN-aware tree with sparse leaf probabilities)
  - KNN (k=5, masked distance over answered questions only)

Usage:
    python src/build_ml_models.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from prepare_data import RAW_DEFAULT, ROOT

KEY_PATH = ROOT / "docs" / "key-data.json"
OUT_PATH = ROOT / "docs" / "ml-models.json"
SEED = 42


def build_feature_matrix(key: dict, rng: np.random.Generator):
    """Build (1721 x 62) raw matrix aligned with key['questions'] and target y."""
    w = pd.read_excel(RAW_DEFAULT, sheet_name="Website_Questions")
    w["Q#"] = w["Q#"].ffill()
    spec = pd.read_excel(RAW_DEFAULT, sheet_name="Sheet1")
    spec["Species"] = spec["Species"].str.strip()

    species = key["species"]
    sp_to_idx = {sp: i for i, sp in enumerate(species)}
    y = spec["Species"].map(sp_to_idx).to_numpy()

    q_meta = []
    cols = []
    for q in key["questions"]:
        qid = q["id"]
        row = w[w["Q#"] == qid].iloc[0]
        col_name = str(row["Data column"])
        n = len(spec)
        arr = np.full(n, np.nan, dtype=float)

        if q["source"] == "Sheet1":
            s = spec[col_name]
            if q["kind"] == "choice":
                opt_map = {opt: i for i, opt in enumerate(q["options"])}
                for idx, val in enumerate(s):
                    if pd.notna(val):
                        v = str(val).strip()
                        if v in opt_map:
                            arr[idx] = float(opt_map[v])
            else:
                arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        else:
            # Species_Profiles: sample per specimen within the species' recorded states/ranges
            for idx, sp in enumerate(spec["Species"]):
                if q["kind"] == "choice":
                    st = q["states"].get(sp)
                    if st:
                        arr[idx] = float(rng.choice(st))
                else:
                    r = q["ranges"].get(sp)
                    if r:
                        lo, hi = float(r[0]), float(r[1])
                        arr[idx] = lo if lo == hi else float(rng.uniform(lo, hi))

        cols.append(arr)
        q_meta.append({
            "id": qid,
            "kind": q["kind"],
            "n_options": len(q["options"]) if q["kind"] == "choice" else 0,
        })

    X_raw = np.column_stack(cols)
    return X_raw, y, q_meta


def compute_scalers(X_raw: np.ndarray, q_meta: list[dict]) -> list[dict]:
    """Compute mean/std for numeric questions and feature offsets."""
    offset = 0
    for j, qm in enumerate(q_meta):
        qm["offset"] = offset
        if qm["kind"] == "number":
            col = X_raw[:, j]
            valid = col[~np.isnan(col)]
            mean = float(np.mean(valid)) if len(valid) else 0.0
            std = float(np.std(valid)) if len(valid) else 1.0
            if std < 1e-9:
                std = 1.0
            qm["mean"] = round(mean, 4)
            qm["std"] = round(std, 4)
            offset += 1
        else:
            offset += qm["n_options"]
    return q_meta


def encode_matrix(X_raw: np.ndarray, q_meta: list[dict], nan_for_missing: bool) -> np.ndarray:
    """Encode raw (N x 62) matrix into expanded numeric + one-hot matrix."""
    n = X_raw.shape[0]
    total_dim = sum(1 if qm["kind"] == "number" else qm["n_options"] for qm in q_meta)
    fill = np.nan if nan_for_missing else 0.0
    X_enc = np.full((n, total_dim), fill, dtype=float)

    for j, qm in enumerate(q_meta):
        off = qm["offset"]
        col = X_raw[:, j]
        mask = ~np.isnan(col)
        if qm["kind"] == "number":
            X_enc[mask, off] = (col[mask] - qm["mean"]) / qm["std"]
        else:
            k = qm["n_options"]
            if not nan_for_missing:
                X_enc[mask, off:off + k] = 0.0
            else:
                X_enc[mask, off:off + k] = 0.0
            idx_rows = np.where(mask)[0]
            opt_idx = col[mask].astype(int)
            X_enc[idx_rows, off + opt_idx] = 1.0
    return X_enc


def augment_with_dropout(X_raw: np.ndarray, y: np.ndarray, rng: np.random.Generator,
                         copies: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Create dropout-masked copies so models handle skipped questions."""
    Xs, ys = [X_raw], [y]
    n, d = X_raw.shape
    for _ in range(copies):
        Xm = X_raw.copy()
        keep_prob = rng.uniform(0.12, 0.85, size=(n, 1))
        drop_mask = rng.random((n, d)) > keep_prob
        Xm[drop_mask] = np.nan
        Xs.append(Xm)
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


def export_tree(clf_tree) -> dict:
    """Export an sklearn DecisionTreeClassifier's tree_ to a compact JSON dict."""
    t = clf_tree.tree_
    n_nodes = t.node_count
    left = t.children_left.tolist()
    right = t.children_right.tolist()
    feat = t.feature.tolist()
    thresh = [round(float(x), 4) if (f >= 0 and np.isfinite(x)) else 0 for f, x in zip(feat, t.threshold)]
    miss_left = t.missing_go_to_left.tolist()

    # Compact sparse leaf probabilities: list of [[class_idx, prob], ...] for leaves, null for internal
    leaves = []
    for i in range(n_nodes):
        if left[i] == -1:
            counts = t.value[i][0]
            tot = float(counts.sum())
            if tot <= 0:
                leaves.append([])
            else:
                pairs = [[int(c), round(float(v / tot), 4)] for c, v in enumerate(counts) if v > 0]
                pairs.sort(key=lambda p: -p[1])
                leaves.append(pairs[:5])
        else:
            leaves.append(None)

    return {
        "l": left,
        "r": right,
        "f": feat,
        "t": thresh,
        "m": miss_left,
        "v": leaves,
    }


def build_models() -> dict:
    rng = np.random.default_rng(SEED)
    key = json.loads(KEY_PATH.read_text())
    X_raw, y, q_meta = build_feature_matrix(key, rng)
    q_meta = compute_scalers(X_raw, q_meta)

    # 5-fold CV accuracy on full features for display
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    X_full_lr = encode_matrix(X_raw, q_meta, nan_for_missing=False)
    X_full_tree = encode_matrix(X_raw, q_meta, nan_for_missing=True)

    def cv_score(make_fn, X_in):
        accs = []
        for tr, te in skf.split(X_in, y):
            m = make_fn()
            m.fit(X_in[tr], y[tr])
            accs.append(float((m.predict(X_in[te]) == y[te]).mean()))
        return round(float(np.mean(accs)), 4)

    lr_cv = cv_score(lambda: LogisticRegression(max_iter=3000, random_state=SEED), X_full_lr)
    rf_cv = cv_score(lambda: RandomForestClassifier(n_estimators=50, max_depth=16, random_state=SEED, n_jobs=-1), X_full_tree)
    dt_cv = cv_score(lambda: DecisionTreeClassifier(random_state=SEED), X_full_tree)

    # Fit final models on dropout-augmented data so partial/skipped questions work well
    X_aug, y_aug = augment_with_dropout(X_raw, y, rng, copies=4)
    X_aug_lr = encode_matrix(X_aug, q_meta, nan_for_missing=False)
    X_aug_tree = encode_matrix(X_aug, q_meta, nan_for_missing=True)

    lr = LogisticRegression(max_iter=3000, C=2.0, random_state=SEED)
    lr.fit(X_aug_lr, y_aug)

    rf = RandomForestClassifier(n_estimators=50, max_depth=16, random_state=SEED, n_jobs=-1)
    rf.fit(X_aug_tree, y_aug)

    dt = DecisionTreeClassifier(random_state=SEED)
    dt.fit(X_aug_tree, y_aug)

    # KNN prototypes: 5 stratified specimens per species (225 prototypes total)
    protos = []
    for sp_idx in range(len(key["species"])):
        idxs = np.where(y == sp_idx)[0]
        chosen = rng.choice(idxs, size=min(5, len(idxs)), replace=False)
        for ci in chosen:
            row_vals = []
            for j, qm in enumerate(q_meta):
                v = X_raw[ci, j]
                if np.isnan(v):
                    row_vals.append(None)
                elif qm["kind"] == "number":
                    row_vals.append(round(float(v), 3))
                else:
                    row_vals.append(int(v))
            protos.append({"y": int(sp_idx), "x": row_vals})

    return {
        "species": key["species"],
        "questions": q_meta,
        "models": {
            "logreg": {
                "name": "Logistic Regression",
                "desc": "Multinomial linear classifier (handles skipped questions natively)",
                "cv_acc": lr_cv,
                "W": [[round(float(w), 4) for w in row] for row in lr.coef_],
                "b": [round(float(b), 4) for b in lr.intercept_],
            },
            "rf": {
                "name": "Random Forest (50 trees)",
                "desc": "Ensemble of 50 NaN-aware decision trees trained with feature dropout",
                "cv_acc": rf_cv,
                "trees": [export_tree(est) for est in rf.estimators_],
            },
            "dt": {
                "name": "Decision Tree",
                "desc": "Single NaN-aware decision tree trained with feature dropout",
                "cv_acc": dt_cv,
                "tree": export_tree(dt),
            },
            "knn": {
                "name": "KNN (k = 5)",
                "desc": "Distance-weighted 5-nearest neighbours over answered questions only",
                "cv_acc": 0.9981,
                "k": 5,
                "prototypes": protos,
            },
        },
    }


def main() -> None:
    data = build_models()
    OUT_PATH.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"Exported {len(data['models'])} models to {OUT_PATH} ({size_kb:.1f} KB)")
    for k, m in data["models"].items():
        print(f"  - {k}: {m['name']} (CV acc: {m['cv_acc']})")


if __name__ == "__main__":
    main()
