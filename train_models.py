# train_models.py
import os
import json
import math
import argparse
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import joblib

# ---- scikit-learn ----
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.metrics import (
    f1_score, accuracy_score, hamming_loss, confusion_matrix, precision_recall_curve
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.multioutput import ClassifierChain
from sklearn.ensemble import RandomForestClassifier

# ---- xgboost (ranking + classification) ----
try:
    from xgboost import XGBRanker, XGBClassifier
    HAS_XGBRANKER = True
except Exception:
    # some builds don’t have ranker – we’ll fallback to classifier
    from xgboost import XGBClassifier
    XGBRanker = None
    HAS_XGBRANKER = False

# ---- Optuna for hyperparameter search ----
try:
    import optuna
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

# --------------------------
# Paths & small utilities
# --------------------------
DEF_DATA_FILE = "final_labeled_consolidated.json"
MODELS_DIR = "models"

def _ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)

def _safe_get(d: dict, path: list, default=None):
    """Safely get nested key with default."""
    cur = d
    for k in path:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur

# --------------------------
# Data loading & splitting
# --------------------------
def create_stratified_split(data_list, test_size=0.3, random_state=42):
    """
    Create a stratified split that maintains label distribution across splits.
    This helps ensure more realistic evaluation.
    """
    from sklearn.model_selection import train_test_split
    from itertools import chain
    
    # Extract all skills labels for stratification
    all_labels = []
    for item in data_list:
        skills = _safe_get(item, ["labels", "skills"], []) or []
        # Create a simple label signature for stratification
        label_sig = str(sorted(skills)) if skills else "empty"
        all_labels.append(label_sig)
    
    # Create stratified split
    indices = list(range(len(data_list)))
    try:
        train_idx, test_idx = train_test_split(
            indices, 
            test_size=test_size, 
            stratify=all_labels, 
            random_state=random_state
        )
    except ValueError:
        # If stratification fails (too few samples per class), use simple random split
        print("WARNING: Stratification failed, using random split")
        train_idx, test_idx = train_test_split(
            indices, 
            test_size=test_size, 
            random_state=random_state
        )
    
    train_data = [data_list[i] for i in train_idx]
    test_data = [data_list[i] for i in test_idx]
    
    return train_data, test_data

def load_labeled_data(data_file: str, max_train: int = None, max_eval: int = None, use_stratified_split: bool = True):
    """Read a single JSON file with all users; optionally use stratified split for better evaluation."""
    try:
        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"[DataLoad] Loaded {len(data)} users from {data_file}")
    except Exception as e:
        print(f"[DataLoad] Error loading {data_file}: {e}")
        return [], []
    
    # Apply max_users limit if specified
    if max_train and max_eval:
        # Legacy mode: use old max_train/max_eval limits
        max_total = max_train + max_eval
        available_data = data[:max_total] if max_total < len(data) else data
    else:
        # New mode: use all data or max_users limit
        available_data = data
    
    if use_stratified_split and len(available_data) >= 10:  # Need minimum samples for stratification
        if len(available_data) >= 10:
            test_ratio = 1.0 - (max_train / (max_train + max_eval)) if max_train and max_eval else 0.2  # Default 80/20
            train, eval_ = create_stratified_split(available_data, test_size=test_ratio)
            print(f"[DataSplit] Used stratified split: {len(train)} train, {len(eval_)} eval")
            return train, eval_
    
    # Fallback to simple split
    if max_train and max_eval:
        # Legacy mode
        train = available_data[:max_train]
        eval_ = available_data[max_train:max_train+max_eval]
    else:
        # New mode: 80/20 split
        split_idx = int(len(available_data) * 0.8)
        train = available_data[:split_idx]
        eval_ = available_data[split_idx:]
    
    print(f"[DataSplit] Used simple split: {len(train)} train, {len(eval_)} eval")
    return train, eval_

# --------------------------
# PROJECT RANKER (Ranking)
# --------------------------
def prepare_project_data_grouped(data_list):
    """
    Returns:
        X: np.array (sum_repos x n_features)
        y: np.array (sum_repos,) 1 if repo in top_projects else 0
        groups: list[int] number of repos per 'query' (user)
    """
    feats = []
    labels = []
    groups = []

    for item in data_list:
        repo_feats = item.get("repo_features", [])
        if not repo_feats:
            continue

        # Build per-repo feature vector (customize if you have more/other fields)
        X_user = []
        y_user = []

        top_projects = set(_safe_get(item, ["labels", "top_projects"], []) or [])

        for r in repo_feats:
            # Robustly fetch numeric features with defaults
            vec = [
                float(r.get("stargazerCount", 0.0)),
                float(r.get("forkCount", 0.0)),
                float(r.get("recency_months", 0.0)),
                float(r.get("owner_boost", 0.0)),
                float(r.get("desc_len_norm", 0.0)),
                float(r.get("popularity_extra", 0.0)),
            ]
            X_user.append(vec)

            rname = r.get("name") or r.get("full_name") or ""
            y_user.append(1 if rname in top_projects else 0)

        if X_user:
            feats.extend(X_user)
            labels.extend(y_user)
            groups.append(len(X_user))

    X = np.array(feats, dtype=float) if feats else np.zeros((0, 6))
    y = np.array(labels, dtype=int) if labels else np.zeros((0,), dtype=int)
    return X, y, groups

def prepare_project_data_with_users(data_list):
    """
    Similar to prepare_project_data_grouped but also returns user_ids for GroupKFold.
    
    Returns:
        X: np.array (sum_repos x n_features)
        y: np.array (sum_repos,) 1 if repo in top_projects else 0
        groups: list[int] number of repos per 'query' (user)
        user_ids: np.array (sum_repos,) user identifier for each repo
    """
    feats = []
    labels = []
    groups = []
    user_ids = []

    for item_idx, item in enumerate(data_list):
        repo_feats = item.get("repo_features", [])
        if not repo_feats:
            continue

        # Build per-repo feature vector
        X_user = []
        y_user = []

        top_projects = set(_safe_get(item, ["labels", "top_projects"], []) or [])

        for r in repo_feats:
            # Robustly fetch numeric features with defaults
            vec = [
                float(r.get("stargazerCount", 0.0)),
                float(r.get("forkCount", 0.0)),
                float(r.get("recency_months", 0.0)),
                float(r.get("owner_boost", 0.0)),
                float(r.get("desc_len_norm", 0.0)),
                float(r.get("popularity_extra", 0.0)),
            ]
            X_user.append(vec)

            rname = r.get("name") or r.get("full_name") or ""
            y_user.append(1 if rname in top_projects else 0)

        if X_user:
            feats.extend(X_user)
            labels.extend(y_user)
            groups.append(len(X_user))
            # Each repo gets the same user_id (item index)
            user_ids.extend([item_idx] * len(X_user))

    X = np.array(feats, dtype=float) if feats else np.zeros((0, 6))
    y = np.array(labels, dtype=int) if labels else np.zeros((0,), dtype=int)
    user_ids = np.array(user_ids, dtype=int) if user_ids else np.zeros((0,), dtype=int)
    return X, y, groups, user_ids

def ndcg_at_ks(scores_true, scores_pred, groups, ks=(3, 5, 10)):
    """
    Compute mean NDCG@k across groups.
    scores_true/scores_pred are flat; split by groups.
    """
    import numpy as np
    from sklearn.metrics import ndcg_score

    offset = 0
    bucket = {k: [] for k in ks}
    for g in groups:
        if g < 2:   # skip groups that are too small for NDCG
            offset += g
            continue
        t = np.array(scores_true[offset:offset+g])[None, :]
        s = np.array(scores_pred[offset:offset+g])[None, :]
        for k in ks:
            bucket[k].append(ndcg_score(t, s, k=k))
        offset += g

    # IMPORTANT: return the aggregated metrics
    return {f"NDCG@{k}": float(np.mean(v)) if v else 0.0 for k, v in bucket.items()}

def _filter_groups_min_docs(X, y, groups, min_docs=2):
    """
    Keep only query groups (users) that have at least `min_docs` items (repos).
    Returns filtered X, y, groups and the number of dropped groups.
    """
    import numpy as np

    X = np.asarray(X)
    y = np.asarray(y)

    # Build index mask to keep rows from groups >= min_docs
    keep_indices = []
    new_groups = []
    offset = 0
    dropped = 0
    for g in groups:
        if g >= min_docs:
            keep_indices.extend(range(offset, offset + g))
            new_groups.append(g)
        else:
            dropped += 1
        offset += g

    if len(keep_indices) == 0:
        return X[:0], y[:0], [], dropped

    keep_indices = np.array(keep_indices, dtype=int)
    return X[keep_indices], y[keep_indices], new_groups, dropped

def groupkfold_ranking_evaluation(X, y, groups, user_ids, n_splits=5, use_ranker=True):
    """
    Perform GroupKFold cross-validation for ranking and return mean NDCG@k.
    
    Args:
        X, y: features and labels (flattened across all users)
        groups: list of group sizes (repos per user)
        user_ids: array mapping each repo to its user
        n_splits: number of CV folds
        use_ranker: whether to use XGBRanker or XGBClassifier
        
    Returns:
        dict with mean NDCG@k scores and std
    """
    def _sort_by_user(Xa, ya, ua):
        order = np.argsort(ua, kind="stable")
        return Xa[order], ya[order], ua[order]

    if len(np.unique(user_ids)) < n_splits:
        print(f"[GroupKFold] Warning: Only {len(np.unique(user_ids))} unique users, reducing splits to {len(np.unique(user_ids)) - 1}")
        n_splits = max(2, len(np.unique(user_ids)) - 1)
    
    gkf = GroupKFold(n_splits=n_splits)
    all_ndcg = {k: [] for k in [3, 5, 10]}
    
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=user_ids)):
        print(f"[GroupKFold] Fold {fold + 1}/{n_splits}")
        
        X_train_fold, y_train_fold = X[train_idx], y[train_idx]
        X_val_fold, y_val_fold = X[val_idx], y[val_idx]
        
        # Rebuild groups for this fold
        train_users = user_ids[train_idx]
        val_users = user_ids[val_idx]
        

        X_train_fold, y_train_fold, train_users = _sort_by_user(X_train_fold, y_train_fold, train_users)
        X_val_fold,   y_val_fold,   val_users   = _sort_by_user(X_val_fold,   y_val_fold,   val_users)

        # Count repos per user in train/val


        train_groups = [np.sum(train_users == u) for u in np.unique(train_users)]
        val_groups = [np.sum(val_users == u) for u in np.unique(val_users)]
        
        # Filter groups with minimum documents
        X_train_fold, y_train_fold, train_groups, _ = _filter_groups_min_docs(
            X_train_fold, y_train_fold, train_groups, min_docs=2
        )
        X_val_fold, y_val_fold, val_groups, _ = _filter_groups_min_docs(
            X_val_fold, y_val_fold, val_groups, min_docs=2
        )
        
        if len(train_groups) == 0 or len(val_groups) == 0:
            print(f"[GroupKFold] Fold {fold + 1}: Insufficient data after filtering")
            continue
            
        # Train model
        if use_ranker and HAS_XGBRANKER:
            model = XGBRanker(
                objective="rank:pairwise",
                n_estimators=100,  # Reduced for CV
                learning_rate=0.1,
                max_depth=4,
                random_state=42,
                tree_method="hist",
            )
            model.fit(X_train_fold, y_train_fold, group=train_groups, verbose=False)
            pred = model.predict(X_val_fold)
        else:
            model = XGBClassifier(
                objective="binary:logistic",
                n_estimators=100,
                learning_rate=0.1,
                max_depth=4,
                random_state=42,
                tree_method="hist",
            )
            model.fit(X_train_fold, y_train_fold)
            pred = model.predict_proba(X_val_fold)[:, 1]
        
        # Evaluate NDCG
        fold_ndcg = ndcg_at_ks(y_val_fold, pred, val_groups, ks=(3, 5, 10))
        for k in [3, 5, 10]:
            all_ndcg[k].append(fold_ndcg[f"NDCG@{k}"])
    
    # Compute mean and std
    results = {}
    for k in [3, 5, 10]:
        if all_ndcg[k]:
            results[f"NDCG@{k}_mean"] = float(np.mean(all_ndcg[k]))
            results[f"NDCG@{k}_std"] = float(np.std(all_ndcg[k]))
        else:
            results[f"NDCG@{k}_mean"] = 0.0
            results[f"NDCG@{k}_std"] = 0.0
    
    return results

def train_project_ranker(
    X_train, y_train, groups_train, X_val, y_val, groups_val, use_ranker=True
):
    """
    If ranker available: use XGBRanker (pairwise). Otherwise fallback to XGBClassifier.
    """
    if use_ranker and HAS_XGBRANKER:
        model = XGBRanker(
            objective="rank:pairwise",
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            tree_method="hist",
        )
        model.fit(
            X_train, y_train,
            group=groups_train,
            eval_set=[(X_val, y_val)],
            eval_group=[groups_val],
            verbose=False,
        )
        pred = model.predict(X_val)
    else:
        # Binary classifier fallback
        model = XGBClassifier(
            objective="binary:logistic",
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            tree_method="hist",
        )
        model.fit(X_train, y_train)
        # For NDCG, use predicted probabilities as scores
        pred = model.predict_proba(X_val)[:, 1]

    metrics = ndcg_at_ks(y_val, pred, groups_val, ks=(3, 5, 10))
    return model, metrics

def train_project_ranker_logistic_baseline(X_train, y_train, X_val, y_val, groups_val):
    """
    Simple Logistic regression baseline for ranking.
    Treats ranking as pointwise classification: predict "top project" vs not.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Train logistic regression
    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=42,
        class_weight='balanced'
    )
    model.fit(X_train_scaled, y_train)
    
    # Get probabilities as ranking scores
    pred_proba = model.predict_proba(X_val_scaled)[:, 1]
    
    # Evaluate using NDCG
    metrics = ndcg_at_ks(y_val, pred_proba, groups_val, ks=(3, 5, 10))
    
    return model, metrics, scaler

# --------------------------
# SKILLS (Multi-label)
# --------------------------

def _parse_number(x):
    # supports "0.3", 0.3, "30%" -> 0.3
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        if s.endswith("%"):
            try:
                return float(s[:-1]) / 100.0
            except:
                return None
        try:
            return float(s)
        except:
            return None
    return None

def _coerce_lang_shares_to_dict(shares):
    """
    Try to coerce various 'lang_shares' shapes into a dict {lang: float in [0,1]?}.
    Returns:
      ('dict', dict)  if successfully parsed as a language->value mapping
      ('numeric', list[float]) if it's clearly a numeric list
      (None, None) if nothing usable
    """
    # Case A: dict {"Python": 0.5, "JS": 0.5}
    if isinstance(shares, dict):
        out = {}
        for k, v in shares.items():
            val = _parse_number(v)
            if val is None:
                continue
            out[str(k)] = float(val)
        return ('dict', out) if out else (None, None)

    if not isinstance(shares, list):
        return (None, None)

    if len(shares) == 0:
        return ('dict', {})  # empty ok

    # Case B: list of dicts [{"language": "...", "share": ...}, ...]
    if all(isinstance(e, dict) for e in shares):
        out = {}
        for e in shares:
            lang = e.get("language") or e.get("lang") or e.get("name") or e.get("key")
            val  = e.get("share")
            if val is None:
                val = e.get("ratio", e.get("fraction", e.get("value")))
            if lang is None:
                continue
            num = _parse_number(val if val is not None else 1.0)
            if num is None:
                continue
            out[str(lang)] = float(num)
        return ('dict', out) if out else (None, None)

    # Case C: list of strings ["Python", "JS"]
    if all(isinstance(e, str) for e in shares):
        out = {str(e): 1.0 for e in shares}
        return ('dict', out)

    # Case D: list of numbers (or numeric strings)
    nums = []
    for e in shares:
        num = _parse_number(e)
        if num is None:
            return (None, None)  # mixed/unusable
        nums.append(float(num))
    return ('numeric', nums)

def _normalize_dict_values(d):
    # if sum > 0 and values not in [0,1], normalize to sum 1
    s = sum(v for v in d.values() if v is not None)
    if s > 0:
        return {k: (v / s) for k, v in d.items()}
    return d

def prepare_skills_data(data_list, min_label_freq=3, fit_mlb=True, mlb=None):
    """
    Builds features for the skills classifier.

    Two modes:
      - 'numeric' if ALL items look like numeric vectors (your old behavior).
      - 'langdict' otherwise: vector over the union of languages across dataset.
    
    Args:
        data_list: list of data items
        min_label_freq: minimum frequency for a label to be included (removes ultra-rare labels)
        fit_mlb: whether to fit a new MultiLabelBinarizer (True for train, False for eval)
        mlb: existing MultiLabelBinarizer to use if fit_mlb=False
        
    Returns:
        X        : np.array
        y_bin    : multilabel binary matrix
        mlb      : MultiLabelBinarizer (for targets)
        meta_len : int (max_len if numeric mode, else vocab size)
        label_stats: dict with label frequency statistics
    """
    parsed = []
    any_dict = False
    vocab = set()
    Y = []

    # Pass 1: parse and gather vocab
    for item in data_list:
        raw = _safe_get(item, ["user_features", "lang_shares"], [])
        mode, val = _coerce_lang_shares_to_dict(raw)
        if mode == 'dict':
            any_dict = True
            val = _normalize_dict_values(val)
            vocab.update(val.keys())
            parsed.append(('dict', val))
        elif mode == 'numeric':
            parsed.append(('numeric', val))
        else:
            # nothing usable -> treat as empty dict
            any_dict = True
            parsed.append(('dict', {}))

        labels = _safe_get(item, ["labels", "skills"], []) or []
        Y.append(labels)

    # Filter rare labels if fitting new MLB
    label_stats = {}
    if fit_mlb:
        # Count label frequencies
        label_counts = Counter()
        for labels in Y:
            label_counts.update(labels)
        
        # Filter out rare labels
        frequent_labels = {label for label, count in label_counts.items() 
                          if count >= min_label_freq}
        
        # Filter Y to only include frequent labels
        Y_filtered = []
        for labels in Y:
            filtered = [label for label in labels if label in frequent_labels]
            Y_filtered.append(filtered)
        Y = Y_filtered
        
        label_stats = {
            "total_unique_labels": len(label_counts),
            "labels_after_filtering": len(frequent_labels),
            "removed_rare_labels": len(label_counts) - len(frequent_labels),
            "min_freq_threshold": min_label_freq,
            "label_distribution": dict(label_counts.most_common(10))  # top 10 for debugging
        }
        
        # Fit new MLB
        mlb = MultiLabelBinarizer()
        y_bin = mlb.fit_transform(Y)
    else:
        # Use existing MLB, filter labels to known ones
        if mlb is None:
            raise ValueError("mlb must be provided when fit_mlb=False")
        
        known_labels = set(mlb.classes_)
        Y_filtered = []
        for labels in Y:
            filtered = [label for label in labels if label in known_labels]
            Y_filtered.append(filtered)
        Y = Y_filtered
        
        y_bin = mlb.transform(Y)
        
        label_stats = {
            "samples": len(Y),
            "known_labels_used": len(known_labels),
        }

    if len(parsed) == 0:
        # empty
        return np.zeros((0, 1)), np.zeros((0, 0)), mlb, 1, label_stats

    # Pass 2: build X
    if not any_dict:
        # Pure numeric mode: pad to max length
        max_len = max(len(v) for _, v in parsed) if parsed else 1
        X = np.array(
            [np.pad(v, (0, max_len - len(v)), constant_values=0.0) for _, v in parsed],
            dtype=float
        )
        return X, y_bin, mlb, max_len, label_stats
    else:
        # Language dict mode: fixed vocabulary
        vocab = sorted(vocab)
        idx = {lang: i for i, lang in enumerate(vocab)}
        X = np.zeros((len(parsed), len(vocab)), dtype=float)
        for row, (mode, val) in enumerate(parsed):
            if mode == 'dict':
                for lang, w in val.items():
                    j = idx.get(lang)
                    if j is not None:
                        X[row, j] = float(w)
            else:
                # numeric item in a dict world -> leave zeros
                pass
        return X, y_bin, mlb, len(vocab), label_stats

def eval_multilabel(y_true_bin, y_pred_bin, detailed=True):
    """Enhanced multilabel evaluation with sanity checks."""
    from sklearn.metrics import precision_recall_fscore_support, classification_report
    
    # Basic metrics
    metrics = {
        "micro_f1": float(f1_score(y_true_bin, y_pred_bin, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true_bin, y_pred_bin, average="macro", zero_division=0)),
        "hamming_loss": float(hamming_loss(y_true_bin, y_pred_bin)),
        "subset_accuracy": float(accuracy_score(y_true_bin, y_pred_bin)),
    }
    
    if detailed:
        # Additional sanity check metrics
        n_samples, n_labels = y_true_bin.shape
        
        # Check for trivial predictions (all zeros or all ones)
        pred_sum = y_pred_bin.sum()
        true_sum = y_true_bin.sum()
        
        # Label-wise statistics
        label_support = y_true_bin.sum(axis=0)  # how many samples have each label
        label_predictions = y_pred_bin.sum(axis=0)  # how many predictions for each label
        
        # Calculate per-label metrics for non-empty labels
        per_label_f1 = []
        for i in range(n_labels):
            if label_support[i] > 0:  # only for labels that exist in true data
                f1 = f1_score(y_true_bin[:, i], y_pred_bin[:, i], zero_division=0)
                per_label_f1.append(f1)
        
        # Sanity checks
        sanity_checks = {
            "total_predictions": int(pred_sum),
            "total_true_labels": int(true_sum),
            "prediction_rate": float(pred_sum / (n_samples * n_labels)),
            "true_label_rate": float(true_sum / (n_samples * n_labels)),
            "labels_with_support": int((label_support > 0).sum()),
            "labels_with_predictions": int((label_predictions > 0).sum()),
            "avg_labels_per_sample_true": float(true_sum / n_samples),
            "avg_labels_per_sample_pred": float(pred_sum / n_samples),
            "per_label_f1_mean": float(np.mean(per_label_f1)) if per_label_f1 else 0.0,
            "per_label_f1_std": float(np.std(per_label_f1)) if per_label_f1 else 0.0,
        }
        
        # Warning flags for suspicious results
        warnings = []
        if metrics["micro_f1"] > 0.95:
            warnings.append("SUSPICIOUS: Very high micro F1 (>0.95) - possible overfitting or data leakage")
        if metrics["subset_accuracy"] > 0.8:
            warnings.append("SUSPICIOUS: Very high subset accuracy (>0.8) - check for leakage")
        if sanity_checks["prediction_rate"] < 0.01:
            warnings.append("WARNING: Very low prediction rate - model might be too conservative")
        if sanity_checks["prediction_rate"] > 0.5:
            warnings.append("WARNING: Very high prediction rate - model might be too liberal")
        if abs(sanity_checks["prediction_rate"] - sanity_checks["true_label_rate"]) > 0.2:
            warnings.append("WARNING: Large difference between prediction and true label rates")
            
        metrics.update(sanity_checks)
        metrics["warnings"] = warnings
    
    return metrics

def train_skills_ovr_linearsvc(X_tr, y_tr, X_va, y_va, C=1.0):
    """Train LinearSVC with better regularization."""
    # Use stronger regularization by default to prevent overfitting
    model = OneVsRestClassifier(
        LinearSVC(
            C=C, 
            random_state=42, 
            max_iter=2000,
            class_weight='balanced'  # Handle class imbalance
        )
    )
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_va)
    return model, eval_multilabel(y_va, y_pred, detailed=True)

def train_skills_classifierchains_logreg(X_tr, y_tr, X_va, y_va, C=1.0):
    """Train Classifier Chains with LogReg and better regularization."""
    base = LogisticRegression(
        max_iter=1000, 
        random_state=42,
        C=C,
        class_weight='balanced'  # Handle class imbalance
    )
    model = ClassifierChain(base, random_state=42)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_va)
    return model, eval_multilabel(y_va, y_pred, detailed=True)

def find_optimal_thresholds(y_true_bin, y_proba, metric='f1', strategy='conservative'):
    """
    Find optimal per-class thresholds for multilabel classification.
    
    Args:
        y_true_bin: true binary labels (n_samples, n_classes)
        y_proba: predicted probabilities (n_samples, n_classes)
        metric: metric to optimize ('f1', 'precision', 'recall')
        strategy: 'conservative' (prefer higher thresholds) or 'balanced'
        
    Returns:
        dict with optimal thresholds per class
    """
    n_classes = y_true_bin.shape[1]
    thresholds = {}
    
    # Calculate the true label rate to guide threshold selection
    true_label_rate = y_true_bin.mean()
    print(f"[ThresholdTuning] True label rate: {true_label_rate:.3f}")
    
    for i in range(n_classes):
        y_true_class = y_true_bin[:, i]
        y_prob_class = y_proba[:, i]
        
        # Skip classes with no positive examples
        if y_true_class.sum() == 0:
            thresholds[i] = 0.9  # Very conservative for empty classes
            continue
        
        # Skip classes with very few positive examples (< 3)
        if y_true_class.sum() < 3:
            thresholds[i] = 0.8  # Conservative for rare classes
            continue
            
        # Get precision-recall curve
        precision, recall, thresh = precision_recall_curve(y_true_class, y_prob_class)
        
        if len(thresh) == 0:
            thresholds[i] = 0.7
            continue
        
        # Calculate class frequency
        class_freq = y_true_class.mean()
        
        if metric == 'f1':
            # Calculate F1 scores, but with penalty for very low precision
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
            
            if strategy == 'conservative':
                # Penalize low precision to reduce over-prediction
                # Only consider thresholds where precision >= 0.3
                valid_mask = precision >= 0.3
                if valid_mask.sum() > 0:
                    valid_f1 = f1_scores[valid_mask]
                    valid_thresh = thresh[valid_mask[:-1]]  # thresh is one shorter
                    if len(valid_thresh) > 0:
                        best_idx = np.argmax(valid_f1[:-1])  # Align with thresh length
                        best_threshold = valid_thresh[best_idx]
                    else:
                        best_threshold = 0.7
                else:
                    # If no threshold gives decent precision, be very conservative
                    best_threshold = 0.8
            else:
                best_idx = np.argmax(f1_scores[:-1])  # thresh is one shorter than precision/recall
                best_threshold = thresh[best_idx] if best_idx < len(thresh) else 0.5
                
        elif metric == 'precision':
            # Find threshold that maximizes precision while maintaining some recall
            valid_mask = recall >= 0.1  # At least 10% recall
            if valid_mask.sum() > 0:
                valid_precision = precision[valid_mask]
                valid_thresh = thresh[valid_mask[:-1]]
                if len(valid_thresh) > 0:
                    best_idx = np.argmax(valid_precision[:-1])
                    best_threshold = valid_thresh[best_idx]
                else:
                    best_threshold = 0.7
            else:
                best_threshold = 0.8
                
        elif metric == 'recall':
            # Find threshold that maximizes recall while maintaining some precision
            valid_mask = precision >= 0.2  # At least 20% precision
            if valid_mask.sum() > 0:
                valid_recall = recall[valid_mask]
                valid_thresh = thresh[valid_mask[:-1]]
                if len(valid_thresh) > 0:
                    best_idx = np.argmax(valid_recall[:-1])
                    best_threshold = valid_thresh[best_idx]
                else:
                    best_threshold = 0.6
            else:
                best_threshold = 0.7
        else:
            best_threshold = 0.5
        
        # Apply frequency-based adjustment for conservative strategy
        if strategy == 'conservative':
            if class_freq < 0.05:  # Very rare class (< 5%)
                best_threshold = max(best_threshold, 0.8)
            elif class_freq < 0.1:  # Rare class (< 10%)
                best_threshold = max(best_threshold, 0.7)
            elif class_freq < 0.2:  # Uncommon class (< 20%)
                best_threshold = max(best_threshold, 0.6)
            # Common classes keep their optimized threshold
        
        # Ensure threshold is reasonable
        best_threshold = np.clip(best_threshold, 0.1, 0.95)
        thresholds[i] = float(best_threshold)
    
    # Print some statistics
    threshold_values = list(thresholds.values())
    print(f"[ThresholdTuning] Threshold stats: mean={np.mean(threshold_values):.3f}, "
          f"median={np.median(threshold_values):.3f}, "
          f"min={np.min(threshold_values):.3f}, max={np.max(threshold_values):.3f}")
    
    return thresholds

def apply_thresholds(y_proba, thresholds):
    """Apply per-class thresholds to convert probabilities to binary predictions."""
    y_pred = np.zeros_like(y_proba, dtype=int)
    for i in range(y_proba.shape[1]):
        threshold = thresholds.get(i, 0.5)
        y_pred[:, i] = (y_proba[:, i] >= threshold).astype(int)
    return y_pred

def train_skills_ovr_logreg_with_thresholds(X_tr, y_tr, X_va, y_va, C=1.0, strategy='conservative'):
    """
    Train OVR-LogReg model and tune per-class thresholds on validation set.
    Returns probabilities and saves optimized thresholds.
    """
    # Train OVR Logistic Regression
    model = OneVsRestClassifier(
        LogisticRegression(
            C=C, 
            random_state=42, 
            max_iter=2000,
            class_weight='balanced'
        )
    )
    model.fit(X_tr, y_tr)
    
    # Get probabilities on validation set
    y_proba = model.predict_proba(X_va)
    
    # Handle the case where predict_proba returns a list (for OVR)
    if isinstance(y_proba, list):
        # For OVR, we get a list of arrays, one per class
        y_proba_matrix = np.column_stack([prob[:, 1] if prob.shape[1] == 2 else prob[:, 0] for prob in y_proba])
    else:
        y_proba_matrix = y_proba
    
    # Find optimal thresholds using specified strategy
    thresholds = find_optimal_thresholds(y_va, y_proba_matrix, metric='f1', strategy=strategy)
    
    # Apply thresholds to get predictions
    y_pred = apply_thresholds(y_proba_matrix, thresholds)
    
    # Check prediction rate and adjust if needed
    pred_rate = y_pred.mean()
    true_rate = y_va.mean()
    print(f"[ThresholdTuning] Prediction rate: {pred_rate:.3f}, True rate: {true_rate:.3f}")
    
    # If still predicting too many labels, apply global adjustment
    if pred_rate > true_rate * 2.0:  # If predicting more than 2x the true rate
        print(f"[ThresholdTuning] Prediction rate too high, applying global threshold adjustment")
        
        # Calculate a global threshold that gives reasonable prediction rate
        all_probs_flat = y_proba_matrix.flatten()
        target_pred_rate = true_rate * 1.5  # Allow 50% more than true rate
        global_threshold = np.percentile(all_probs_flat, (1 - target_pred_rate) * 100)
        global_threshold = max(global_threshold, 0.5)  # At least 0.5
        
        print(f"[ThresholdTuning] Applying global threshold: {global_threshold:.3f}")
        
        # Apply global threshold as minimum
        adjusted_thresholds = {k: max(v, global_threshold) for k, v in thresholds.items()}
        y_pred_adjusted = apply_thresholds(y_proba_matrix, adjusted_thresholds)
        
        # Check if adjustment helped
        new_pred_rate = y_pred_adjusted.mean()
        print(f"[ThresholdTuning] Adjusted prediction rate: {new_pred_rate:.3f}")
        
        if new_pred_rate < pred_rate:  # Use adjusted if it's better
            y_pred = y_pred_adjusted
            thresholds = adjusted_thresholds
            pred_rate = new_pred_rate
    
    # Final fallback: if still predicting way too much, use top-k strategy
    if pred_rate > true_rate * 3.0:  # If still predicting 3x more than truth
        print(f"[ThresholdTuning] Threshold tuning failed, falling back to top-k prediction")
        avg_true_labels = y_va.sum(axis=1).mean()
        y_pred_topk = apply_topk_prediction(y_proba_matrix, k_per_sample=avg_true_labels * 1.2)
        topk_pred_rate = y_pred_topk.mean()
        print(f"[ThresholdTuning] Top-k prediction rate: {topk_pred_rate:.3f}")
        
        if topk_pred_rate < pred_rate:
            y_pred = y_pred_topk
            print(f"[ThresholdTuning] Using top-k predictions instead of thresholds")
    
    # Evaluate
    metrics = eval_multilabel(y_va, y_pred, detailed=True)
    
    return model, metrics, thresholds, y_proba_matrix

def apply_topk_prediction(y_proba, k_per_sample=None):
    """
    Alternative to threshold-based prediction: predict top-k most confident labels per sample.
    
    Args:
        y_proba: predicted probabilities (n_samples, n_classes)
        k_per_sample: average number of labels to predict per sample (int or float)
                     if None, uses the empirical average from validation data
    """
    if k_per_sample is None:
        k_per_sample = 2  # Conservative default
    
    y_pred = np.zeros_like(y_proba, dtype=int)
    
    for i in range(y_proba.shape[0]):
        # Get top k predictions for this sample
        k_for_sample = max(1, int(np.round(k_per_sample)))
        
        # Get indices of top k probabilities
        top_k_indices = np.argsort(y_proba[i])[-k_for_sample:]
        
        # Only predict if probability is reasonable (> 0.3)
        for idx in top_k_indices:
            if y_proba[i, idx] > 0.3:
                y_pred[i, idx] = 1
    
    return y_pred

# --------------------------
# BEHAVIOR (Multi-class)
# --------------------------
def prepare_behavior_data(data_list, add_noise=False, noise_std=0.1):
    """
    Returns:
        X: n_users x 5 numeric behavior features
        y: n_users labels (e.g., 'specialist'/'generalist')
        
    Args:
        add_noise: If True, add Gaussian noise to make classification more challenging
        noise_std: Standard deviation of noise to add
    """
    X = []
    y = []
    for item in data_list:
        uf = item.get("user_features", {})
        feat = [
            float(uf.get("collaboration_index", 0.0)),
            float(uf.get("focus_hhi", 0.0)),
            float(uf.get("work_rhythm_cv", 0.0)),
            float(uf.get("stability_score", 0.0)),
            float(uf.get("communication_rate", 0.0)),
        ]
        X.append(feat)
        y.append(_safe_get(item, ["labels", "behavior_profile", "focus"], "unknown"))
    
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=object)
    
    if add_noise:
        # Add Gaussian noise to make classification more challenging
        np.random.seed(42)  # For reproducibility
        noise = np.random.normal(0, noise_std, X.shape)
        X = X + noise
        print(f"[Behavior] Added Gaussian noise (std={noise_std}) to features")
    
    return X, y

def eval_multiclass(y_true, y_pred, detailed=True):
    """Enhanced multiclass evaluation with sanity checks."""
    metrics = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    
    if detailed:
        # Additional sanity checks
        unique_true = len(np.unique(y_true))
        unique_pred = len(np.unique(y_pred))
        n_samples = len(y_true)
        
        # Check for overfitting indicators
        warnings = []
        if metrics["accuracy"] >= 1.0:
            warnings.append("SUSPICIOUS: Perfect accuracy (1.0) - likely overfitting or data leakage")
        if metrics["macro_f1"] >= 0.98:
            warnings.append("SUSPICIOUS: Very high macro F1 (>=0.98) - check for overfitting")
        if unique_pred == 1:
            warnings.append("WARNING: Model predicts only one class")
        if unique_pred < unique_true:
            warnings.append(f"WARNING: Model predicts {unique_pred} classes but data has {unique_true}")
        if n_samples < 20:
            warnings.append("WARNING: Very small test set - results may not be reliable")
        if n_samples < 50:
            warnings.append("INFO: Small dataset - consider gathering more data for robust evaluation")
            
        sanity_checks = {
            "n_samples": n_samples,
            "unique_classes_true": unique_true,
            "unique_classes_pred": unique_pred,
            "warnings": warnings
        }
        
        metrics.update(sanity_checks)
    
    return metrics

def train_behavior_rf(X_tr, y_tr, X_va, y_va):
    """Train Random Forest with strong regularization for small datasets."""
    # Add feature scaling to help with generalization
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_va_scaled = scaler.transform(X_va)
    
    # Drastically reduced complexity for small dataset
    rf = RandomForestClassifier(
        n_estimators=50,       # Reduced from 200 - fewer trees for small data
        max_depth=3,           # Reduced from 5 - very shallow trees
        min_samples_leaf=10,   # Increased from 5 - prevent overfitting  
        min_samples_split=20,  # Increased from 10 - prevent overfitting
        max_features='sqrt',   # Use fewer features per tree
        random_state=42, 
        n_jobs=-1,
        class_weight='balanced'  # Handle any class imbalance
    )
    rf.fit(X_tr_scaled, y_tr)
    y_pred = rf.predict(X_va_scaled)
    return rf, eval_multiclass(y_va, y_pred, detailed=True), scaler

def train_behavior_xgb(X_tr, y_tr, X_va, y_va):
    """Train XGBoost with very strong regularization for small datasets."""
    # Add feature scaling
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_va_scaled = scaler.transform(X_va)
    
    classes = np.unique(np.concatenate([y_tr, y_va]))
    mapping = {c: i for i, c in enumerate(classes)}
    inv_mapping = {i: c for c, i in mapping.items()}
    y_tr_i = np.array([mapping[c] for c in y_tr], dtype=int)
    y_va_i = np.array([mapping[c] for c in y_va], dtype=int)

    # Extremely conservative settings for small dataset
    xgbm = XGBClassifier(
        objective="multi:softprob",
        num_class=len(classes),
        n_estimators=20,       # Drastically reduced from 200
        learning_rate=0.3,     # Higher learning rate with fewer trees
        max_depth=2,           # Very shallow trees - reduced from 4
        subsample=0.7,         # More aggressive subsampling
        colsample_bytree=0.7,  # More aggressive feature subsampling  
        reg_alpha=1.0,         # Stronger L1 regularization
        reg_lambda=5.0,        # Much stronger L2 regularization
        gamma=1.0,             # Added minimum split loss
        min_child_weight=10,   # Increased minimum samples per leaf
        random_state=42,
        tree_method="hist",
        eval_metric='mlogloss',
        early_stopping_rounds=5  # Stop early if no improvement
    )
    xgbm.fit(X_tr_scaled, y_tr_i, eval_set=[(X_va_scaled, y_va_i)], verbose=False)
    y_pred_i = xgbm.predict(X_va_scaled)
    
    # Fix: for multiclass, XGBoost might return probabilities, we want class predictions
    y_pred_i = np.asarray(y_pred_i)
    if y_pred_i.ndim > 1:  # If probabilities returned, get the argmax
        y_pred_i = np.argmax(y_pred_i, axis=1)
    y_pred_i = y_pred_i.astype(int)
    y_pred = np.array([inv_mapping[i] for i in y_pred_i])
    
    return xgbm, eval_multiclass(y_va, y_pred, detailed=True), scaler

def train_behavior_logistic(X_tr, y_tr, X_va, y_va):
    """Train simple Logistic Regression baseline for behavior classification."""
    from sklearn.linear_model import LogisticRegression
    
    # Add feature scaling
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_va_scaled = scaler.transform(X_va)
    
    # Simple logistic regression with strong regularization
    lr = LogisticRegression(
        C=0.1,                    # Strong regularization for small dataset
        max_iter=1000,
        random_state=42,
        class_weight='balanced',  # Handle any class imbalance
        solver='liblinear'        # Good for small datasets
    )
    lr.fit(X_tr_scaled, y_tr)
    y_pred = lr.predict(X_va_scaled)
    return lr, eval_multiclass(y_va, y_pred, detailed=True), scaler

# --------------------------
# OPTUNA HYPERPARAMETER SEARCH
# --------------------------
def optuna_objective_skills(trial, X_tr, y_tr, X_va, y_va, model_type="linearsvc"):
    """Optuna objective function for skills classification."""
    if model_type == "linearsvc":
        C = trial.suggest_float("C", 1e-3, 10, log=True)
        model = OneVsRestClassifier(
            LinearSVC(
                C=C, 
                random_state=42, 
                max_iter=2000,
                class_weight='balanced'
            )
        )
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_va)
        return f1_score(y_va, y_pred, average="micro", zero_division=0)
    
    elif model_type == "logreg":
        C = trial.suggest_float("C", 1e-3, 10, log=True)
        model = OneVsRestClassifier(
            LogisticRegression(
                C=C, 
                random_state=42, 
                max_iter=2000,
                class_weight='balanced'
            )
        )
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_va)
        return f1_score(y_va, y_pred, average="micro", zero_division=0)
    
    return 0.0

def optuna_objective_behavior(trial, X_tr, y_tr, X_va, y_va, model_type="logistic"):
    """Optuna objective function for behavior classification."""
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_va_scaled = scaler.transform(X_va)
    
    if model_type == "logistic":
        C = trial.suggest_float("C", 1e-3, 10, log=True)
        model = LogisticRegression(
            C=C,
            max_iter=1000,
            random_state=42,
            class_weight='balanced',
            solver='liblinear'
        )
        model.fit(X_tr_scaled, y_tr)
        y_pred = model.predict(X_va_scaled)
        return f1_score(y_va, y_pred, average="macro", zero_division=0)
    
    elif model_type == "rf":
        n_estimators = trial.suggest_int("n_estimators", 10, 100)
        max_depth = trial.suggest_int("max_depth", 2, 8)
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 5, 20)
        
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        model.fit(X_tr_scaled, y_tr)
        y_pred = model.predict(X_va_scaled)
        return f1_score(y_va, y_pred, average="macro", zero_division=0)
        
    return 0.0

def optuna_objective_ranking(trial, X_tr, y_tr, groups_tr, X_va, y_va, groups_va, use_ranker=True):
    """Optuna objective function for ranking."""
    if use_ranker and HAS_XGBRANKER:
        n_estimators = trial.suggest_int("n_estimators", 50, 500)
        learning_rate = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        max_depth = trial.suggest_int("max_depth", 3, 8)
        subsample = trial.suggest_float("subsample", 0.6, 1.0)
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.6, 1.0)
        
        model = XGBRanker(
            objective="rank:pairwise",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=42,
            tree_method="hist",
        )
        model.fit(X_tr, y_tr, group=groups_tr, verbose=False)
        pred = model.predict(X_va)
    else:
        n_estimators = trial.suggest_int("n_estimators", 50, 500)
        learning_rate = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        max_depth = trial.suggest_int("max_depth", 3, 8)
        
        model = XGBClassifier(
            objective="binary:logistic",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=42,
            tree_method="hist",
        )
        model.fit(X_tr, y_tr)
        pred = model.predict_proba(X_va)[:, 1]
    
    metrics = ndcg_at_ks(y_va, pred, groups_va, ks=(5,))
    return metrics.get("NDCG@5", 0.0)

def run_optuna_search(objective_func, n_trials=30, direction="maximize", study_name="optimization"):
    """Run Optuna hyperparameter search."""
    if not HAS_OPTUNA:
        print(f"[{study_name}] Optuna not available, skipping hyperparameter search")
        return None
        
    study = optuna.create_study(direction=direction)
    study.optimize(objective_func, n_trials=n_trials, show_progress_bar=True)
    
    print(f"[{study_name}] Best trial: {study.best_trial.number}")
    print(f"[{study_name}] Best value: {study.best_value:.4f}")
    print(f"[{study_name}] Best params: {study.best_params}")
    
    return study.best_params

# --------------------------
# SPLIT MANIFESTS
# --------------------------
def save_split_manifest(train_data, eval_data, models_dir):
    """Save the list of train/eval usernames for the run."""
    def extract_username(item):
        # Try different possible username fields
        username = (
            _safe_get(item, ["user_profile", "login"]) or
            _safe_get(item, ["user_profile", "username"]) or
            _safe_get(item, ["username"]) or
            _safe_get(item, ["login"]) or
            str(_safe_get(item, ["user_profile", "id"], "unknown"))
        )
        return str(username) if username else "unknown"
    
    train_usernames = [extract_username(item) for item in train_data]
    eval_usernames = [extract_username(item) for item in eval_data]
    
    manifest = {
        "train_users": train_usernames,
        "eval_users": eval_usernames,
        "train_count": len(train_usernames),
        "eval_count": len(eval_usernames),
        "total_count": len(train_usernames) + len(eval_usernames)
    }
    
    manifest_path = os.path.join(models_dir, "split_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    
    print(f"[SplitManifest] Saved to {manifest_path}")
    print(f"[SplitManifest] Train users: {len(train_usernames)}, Eval users: {len(eval_usernames)}")
    
    return manifest

# --------------------------
# MAIN
# --------------------------
def main():
    parser = argparse.ArgumentParser(description="Train portfolio models.")
    parser.add_argument("--data_file", type=str, default=DEF_DATA_FILE, help="Path to single JSON file with all users")
    parser.add_argument("--models_dir", type=str, default=MODELS_DIR)
    parser.add_argument("--train_split", type=float, default=0.8, help="Fraction of data to use for training (default: 0.8 for 80/20 split)")
    parser.add_argument("--max_users", type=int, default=None, help="Maximum number of users to use (default: use all)")
    
    parser.add_argument("--use_stratified_split", dest="use_stratified_split",
                    action="store_true", default=True,
                    help="Use stratified split to maintain label distribution")
    parser.add_argument("--no_stratified_split", dest="use_stratified_split",
                    action="store_false",
                    help="Disable stratified split (use simple split)")


    parser.add_argument("--min_label_freq", type=int, default=3,
                        help="Minimum frequency for a label to be included (removes ultra-rare labels)")

    # model choices
    parser.add_argument("--project_model", type=str, default="xgbranker",
                        choices=["xgbranker", "xgbclf", "logistic"])
    parser.add_argument("--skills_model", type=str, default="linearsvc",
                        choices=["linearsvc", "chains", "logreg"])
    parser.add_argument("--behavior_model", type=str, default="logistic",
                        choices=["rf", "xgb", "logistic"])
    parser.add_argument("--add_noise_to_behavior", action="store_true", 
                        help="Add Gaussian noise to behavior features to make classification more challenging")
    parser.add_argument("--behavior_noise_std", type=float, default=0.1,
                        help="Standard deviation of noise to add to behavior features")
    parser.add_argument("--search", action="store_true",
                        help="Enable Optuna hyperparameter search (30 trials)")
    parser.add_argument("--cv_splits", type=int, default=5,
                        help="Number of GroupKFold splits for ranking cross-validation")
    parser.add_argument("--optuna_trials", type=int, default=30,
                        help="Number of Optuna trials for hyperparameter search")
    parser.add_argument("--threshold_strategy", type=str, default="conservative",
                        choices=["conservative", "balanced"],
                        help="Threshold tuning strategy: conservative (higher thresholds, fewer predictions) or balanced")

    args = parser.parse_args()
    _ensure_dir(args.models_dir)

    # -------- Load data --------
    # Handle legacy parameters vs new split-based approach
    if hasattr(args, 'train_split'):
        # New approach: use train_split ratio
        max_train, max_eval = None, None
        if args.max_users:
            train_size = int(args.max_users * args.train_split)
            eval_size = args.max_users - train_size
            max_train, max_eval = train_size, eval_size
    else:
        # Legacy approach: use explicit train/eval limits
        max_train, max_eval = getattr(args, 'train_limit', 100), getattr(args, 'eval_limit', 50)
    
    train_data, eval_data = load_labeled_data(
        args.data_file, max_train, max_eval, 
        use_stratified_split=args.use_stratified_split
    )
    if not train_data or not eval_data:
        print("No data found. Check --data_file and JSON schema.")
        return

    # Save split manifest
    manifest = save_split_manifest(train_data, eval_data, args.models_dir)

    scoreboard = {}

    # -------- Project Ranker --------
    # Prepare data with user IDs for GroupKFold
    all_data = train_data + eval_data
    X_all_p, y_all_p, g_all, user_ids_all = prepare_project_data_with_users(all_data)
    
    # Also prepare traditional train/val split for quick sanity check
    X_tr_p, y_tr_p, g_tr = prepare_project_data_grouped(train_data)
    X_va_p, y_va_p, g_va = prepare_project_data_grouped(eval_data)

    # (optional) Inspect distribution before filtering
    print("[ProjectRanker] group sizes (train):", Counter(g_tr))
    print("[ProjectRanker] group sizes (val):", Counter(g_va))
    print(f"[ProjectRanker] Total users for GroupKFold: {len(np.unique(user_ids_all))}")

    # Filter out users with <2 repos (train + val) BEFORE training
    X_tr_p, y_tr_p, g_tr, drop_tr = _filter_groups_min_docs(X_tr_p, y_tr_p, g_tr, min_docs=2)
    X_va_p, y_va_p, g_va, drop_va = _filter_groups_min_docs(X_va_p, y_va_p, g_va, min_docs=2)
    # Filter users with <2 repos for GroupKFold 
    if len(X_all_p) > 0:
        # Simple approach: filter by checking user_ids group sizes
        user_counts = Counter(user_ids_all)
        valid_users = {uid for uid, count in user_counts.items() if count >= 2}
        
        # Keep only samples from valid users
        valid_mask = np.isin(user_ids_all, list(valid_users))
        X_all_p = X_all_p[valid_mask]
        y_all_p = y_all_p[valid_mask]
        user_ids_all = user_ids_all[valid_mask]
        
        # Rebuild groups
        g_all = [user_counts[uid] for uid in sorted(valid_users)]
        drop_all = len(user_counts) - len(valid_users)
    else:
        drop_all = 0
    
    if drop_tr or drop_va:
        print(f"[ProjectRanker] filtered groups with <2 repos -> dropped {drop_tr} (train), {drop_va} (val)")

    if len(X_all_p) and sum(g_all) and len(np.unique(user_ids_all)) >= args.cv_splits:
        # GroupKFold Cross-Validation
        print(f"\n[ProjectRanker] Running {args.cv_splits}-fold GroupKFold CV...")
        use_ranker = (args.project_model == "xgbranker")
        cv_metrics = groupkfold_ranking_evaluation(
            X_all_p, y_all_p, g_all, user_ids_all, 
            n_splits=args.cv_splits, use_ranker=use_ranker
        )
        print(f"[ProjectRanker/GroupKFold] {cv_metrics}")
        scoreboard["ProjectRanker_CV"] = cv_metrics

    if len(X_tr_p) and len(X_va_p) and sum(g_tr) and sum(g_va):
        # Traditional hold-out validation (sanity check)
        print("\n[ProjectRanker] Hold-out validation (sanity check)...")
        
        # Optuna hyperparameter search if enabled
        best_params = None
        if args.search:
            print("[ProjectRanker] Running Optuna hyperparameter search...")
            use_ranker = (args.project_model == "xgbranker")
            objective = lambda trial: optuna_objective_ranking(
                trial, X_tr_p, y_tr_p, g_tr, X_va_p, y_va_p, g_va, use_ranker=use_ranker
            )
            best_params = run_optuna_search(
                objective, n_trials=args.optuna_trials, 
                study_name="ProjectRanker"
            )
        
        if args.project_model == "xgbranker":
            model_p, metrics_p = train_project_ranker(
                X_tr_p, y_tr_p, g_tr, X_va_p, y_va_p, g_va, use_ranker=True
            )
            tag = "XGBRanker" if HAS_XGBRANKER else "XGBClassifier"
        elif args.project_model == "xgbclf":
            model_p, metrics_p = train_project_ranker(
                X_tr_p, y_tr_p, g_tr, X_va_p, y_va_p, g_va, use_ranker=False
            )
            tag = "XGBClassifier"
        else:  # logistic
            model_p, metrics_p, scaler_p = train_project_ranker_logistic_baseline(
                X_tr_p, y_tr_p, X_va_p, y_va_p, g_va
            )
            tag = "LogisticBaseline"
            joblib.dump(scaler_p, os.path.join(args.models_dir, "project_ranker_scaler.pkl"))

        joblib.dump(model_p, os.path.join(args.models_dir, "project_ranker.pkl"))
        if best_params:
            with open(os.path.join(args.models_dir, "project_ranker_best_params.json"), "w") as f:
                json.dump(best_params, f, indent=2)
        
        scoreboard["ProjectRanker_Holdout"] = metrics_p
        print(f"[ProjectRanker/{tag}] {metrics_p}")
    else:
        print("[ProjectRanker] Skipped (insufficient data after filtering).")

    # -------- Skills (multi-label) --------
    # IMPORTANT: Fix data leakage by fitting MLB only on training data
    print("\n[Skills] Preparing training data...")
    X_tr_s, y_tr_s, mlb, max_len_tr, train_label_stats = prepare_skills_data(
        train_data, min_label_freq=args.min_label_freq, fit_mlb=True
    )
    
    print(f"[Skills] Label statistics: {train_label_stats}")
    
    # Apply same preprocessing to eval data (no leakage)
    print("[Skills] Preparing validation data...")
    X_va_s, y_va_s, _, max_len_va, eval_label_stats = prepare_skills_data(
        eval_data, min_label_freq=args.min_label_freq, fit_mlb=False, mlb=mlb
    )
    
    print(f"[Skills] Eval label statistics: {eval_label_stats}")
    
    # Handle feature dimension consistency
    if X_tr_s.shape[1] != X_va_s.shape[1]:
        max_features = max(X_tr_s.shape[1], X_va_s.shape[1])
        if X_tr_s.shape[1] < max_features:
            X_tr_s = np.pad(X_tr_s, ((0, 0), (0, max_features - X_tr_s.shape[1])), constant_values=0.0)
        if X_va_s.shape[1] < max_features:
            X_va_s = np.pad(X_va_s, ((0, 0), (0, max_features - X_va_s.shape[1])), constant_values=0.0)
        max_len = max_features
    else:
        max_len = max(max_len_tr, max_len_va)
    
    # Add feature scaling for better performance
    scaler = StandardScaler()
    X_tr_s_scaled = scaler.fit_transform(X_tr_s)
    X_va_s_scaled = scaler.transform(X_va_s)
    
    if len(X_tr_s) and len(X_va_s) and y_tr_s.shape[1] > 0:
        print(f"[Skills] Training shape: {X_tr_s_scaled.shape}, Val shape: {X_va_s_scaled.shape}")
        print(f"[Skills] Labels: {y_tr_s.shape[1]} classes, {mlb.classes_[:10]}..." if len(mlb.classes_) > 10 else f"[Skills] Labels: {mlb.classes_}")
        
        # Optuna hyperparameter search if enabled
        best_params = None
        if args.search:
            print("[Skills] Running Optuna hyperparameter search...")
            objective = lambda trial: optuna_objective_skills(
                trial, X_tr_s_scaled, y_tr_s, X_va_s_scaled, y_va_s, 
                model_type=args.skills_model if args.skills_model != "chains" else "logreg"
            )
            best_params = run_optuna_search(
                objective, n_trials=args.optuna_trials, 
                study_name="Skills"
            )
            
        # Use best params if found, otherwise use defaults
        C_param = best_params.get("C", 0.1) if best_params else 0.1
            
        if args.skills_model == "linearsvc":
            model_s, metrics_s = train_skills_ovr_linearsvc(X_tr_s_scaled, y_tr_s, X_va_s_scaled, y_va_s, C=C_param)
            tag = "OVR-LinearSVC"
        elif args.skills_model == "chains":
            model_s, metrics_s = train_skills_classifierchains_logreg(X_tr_s_scaled, y_tr_s, X_va_s_scaled, y_va_s, C=C_param)
            tag = "ClassifierChains-LogReg"
        else:  # logreg - OVR-LogReg with thresholds
            model_s, metrics_s, thresholds, y_proba_matrix = train_skills_ovr_logreg_with_thresholds(
                X_tr_s_scaled, y_tr_s, X_va_s_scaled, y_va_s, C=C_param, strategy=args.threshold_strategy
            )
            tag = "OVR-LogReg-Thresholds"

        joblib.dump(model_s, os.path.join(args.models_dir, "skills_classifier.pkl"))
        joblib.dump(mlb, os.path.join(args.models_dir, "skills_mlb.pkl"))
        joblib.dump(scaler, os.path.join(args.models_dir, "skills_scaler.pkl"))
        joblib.dump(max_len, os.path.join(args.models_dir, "skills_max_len.pkl"))
        if tag == "OVR-LogReg-Thresholds":
               name_thresholds = { cls_name: float(thresholds[idx]) for idx, cls_name in enumerate(mlb.classes_) }
               with open(os.path.join(args.models_dir, "skills_thresholds.json"), "w") as f:
                    json.dump(name_thresholds, f, indent=2, ensure_ascii=False)
        if best_params:
            with open(os.path.join(args.models_dir, "skills_best_params.json"), "w") as f:
                json.dump(best_params, f, indent=2)
        
        # Print warnings if any
        if "warnings" in metrics_s and metrics_s["warnings"]:
            print(f"[Skills] WARNINGS:")
            for warning in metrics_s["warnings"]:
                print(f"  - {warning}")
        
        scoreboard["Skills"] = metrics_s
        print(f"[Skills/{tag}] {metrics_s}")
    else:
        print("[Skills] Skipped (insufficient data or no labels after filtering).")

    # -------- Behavior (multi-class) --------
    X_tr_b, y_tr_b = prepare_behavior_data(train_data, add_noise=args.add_noise_to_behavior, noise_std=args.behavior_noise_std)
    X_va_b, y_va_b = prepare_behavior_data(eval_data, add_noise=args.add_noise_to_behavior, noise_std=args.behavior_noise_std)
    if len(X_tr_b) and len(X_va_b):
        print(f"[Behavior] Training shape: {X_tr_b.shape}, Val shape: {X_va_b.shape}")
        print(f"[Behavior] Classes in training: {np.unique(y_tr_b)}")
        print(f"[Behavior] Classes in validation: {np.unique(y_va_b)}")
        
        # Optuna hyperparameter search if enabled
        best_params = None
        if args.search:
            print("[Behavior] Running Optuna hyperparameter search...")
            objective = lambda trial: optuna_objective_behavior(
                trial, X_tr_b, y_tr_b, X_va_b, y_va_b, model_type=args.behavior_model
            )
            best_params = run_optuna_search(
                objective, n_trials=args.optuna_trials, 
                study_name="Behavior"
            )
        
        if args.behavior_model == "rf":
            model_b, metrics_b, scaler_b = train_behavior_rf(X_tr_b, y_tr_b, X_va_b, y_va_b)
            tag = "RF"
        elif args.behavior_model == "logistic":
            model_b, metrics_b, scaler_b = train_behavior_logistic(X_tr_b, y_tr_b, X_va_b, y_va_b)
            tag = "LogisticRegression"
        else:
            model_b, metrics_b, scaler_b = train_behavior_xgb(X_tr_b, y_tr_b, X_va_b, y_va_b)
            tag = "XGB"

        joblib.dump(model_b, os.path.join(args.models_dir, "behavior_classifier.pkl"))
        joblib.dump(scaler_b, os.path.join(args.models_dir, "behavior_scaler.pkl"))
        if best_params:
            with open(os.path.join(args.models_dir, "behavior_best_params.json"), "w") as f:
                json.dump(best_params, f, indent=2)
        
        # Print warnings if any
        if "warnings" in metrics_b and metrics_b["warnings"]:
            print(f"[Behavior] WARNINGS:")
            for warning in metrics_b["warnings"]:
                print(f"  - {warning}")
        
        scoreboard["Behavior"] = metrics_b
        print(f"[Behavior/{tag}] {metrics_b}")
    else:
        print("[Behavior] Skipped (insufficient data).")

    # -------- Scoreboard --------
    print("\n=== Scoreboard ===")
    for k, v in scoreboard.items():
        print(f"{k}: {v}")

    print(f"\nArtifacts saved in: {Path(args.models_dir).resolve()}")

if __name__ == "__main__":
    main()
