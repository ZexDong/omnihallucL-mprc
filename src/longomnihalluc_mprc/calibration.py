from __future__ import annotations

import hashlib
import itertools
import math
import os
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from joblib import Parallel, delayed
except Exception:  # pragma: no cover - joblib is a scikit-learn dependency.
    Parallel = None
    delayed = None


BRANCHES = ("sh30", "sh60", "seg60", "seg90", "swap60")


def stable_fold(video_id: str, n_folds: int = 5) -> int:
    digest = hashlib.md5(str(video_id).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % n_folds


def yesno_to_int(value: Any) -> int | None:
    text = str(value or "").strip().lower()
    if text.startswith("yes"):
        return 1
    if text.startswith("no"):
        return 0
    return None


def finite_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def aggregate(values: Iterable[float], kind: str) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if not vals:
        return float("nan")
    if kind == "mean":
        return statistics.fmean(vals)
    if kind == "std":
        return statistics.pstdev(vals) if len(vals) > 1 else 0.0
    if kind == "min":
        return min(vals)
    if kind == "max":
        return max(vals)
    if kind == "absmax":
        return max(abs(v) for v in vals)
    raise ValueError(kind)


def pair_metrics(labels: np.ndarray, pair_ids: list[str], preds: dict[int, int]) -> dict[str, Any]:
    n = correct = pred_yes = 0
    yes_n = no_n = yes_correct = no_correct = 0
    by_pair: dict[str, list[int]] = defaultdict(list)
    for i, pred in preds.items():
        label = int(labels[i])
        n += 1
        correct += int(pred == label)
        pred_yes += int(pred == 1)
        yes_n += int(label == 1)
        no_n += int(label == 0)
        yes_correct += int(label == 1 and pred == label)
        no_correct += int(label == 0 and pred == label)
        by_pair[pair_ids[i]].append(i)

    pair_total = pair_correct = 0
    patterns = Counter()
    for idxs in by_pair.values():
        if len(idxs) != 2:
            continue
        yes = next((i for i in idxs if labels[i] == 1), None)
        no = next((i for i in idxs if labels[i] == 0), None)
        if yes is None or no is None or yes not in preds or no not in preds:
            continue
        pattern = ("Y" if preds[yes] == 1 else "N") + ("Y" if preds[no] == 1 else "N")
        patterns[pattern] += 1
        pair_total += 1
        pair_correct += int(pattern == "YN")

    return {
        "rows": n,
        "pairs": pair_total,
        "correct_pairs": pair_correct,
        "pair_acc": pair_correct / pair_total if pair_total else 0.0,
        "item_acc": correct / n if n else 0.0,
        "pY": pred_yes / n if n else 0.0,
        "yes_recall": yes_correct / yes_n if yes_n else 0.0,
        "no_recall": no_correct / no_n if no_n else 0.0,
        "YN": patterns["YN"] / pair_total if pair_total else 0.0,
        "YY": patterns["YY"] / pair_total if pair_total else 0.0,
        "NY": patterns["NY"] / pair_total if pair_total else 0.0,
        "NN": patterns["NN"] / pair_total if pair_total else 0.0,
    }


def model_score(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        if proba.ndim == 2 and proba.shape[1] > 1:
            return proba[:, 1]
        return proba.ravel()
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return model.predict(x)


def tune_threshold(
    labels: np.ndarray,
    pair_ids: list[str],
    idxs: list[int],
    scores: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    vals = sorted({float(scores[i]) for i in idxs if math.isfinite(float(scores[i]))})
    if not vals:
        return 0.5, pair_metrics(labels, pair_ids, {i: 0 for i in idxs})
    candidates: list[float]
    if len(vals) > 250:
        candidates = [float(np.quantile(vals, q)) for q in np.linspace(0.01, 0.99, 199)]
        candidates.extend([vals[0] - 1e-6, vals[-1] + 1e-6])
    else:
        candidates = [vals[0] - 1e-6, vals[-1] + 1e-6, *vals]
    best_thr = candidates[0]
    best_metrics: dict[str, Any] | None = None
    best_key: tuple[float, float, float] | None = None
    for thr in candidates:
        preds = {i: int(float(scores[i]) >= thr) for i in idxs if math.isfinite(float(scores[i]))}
        metrics = pair_metrics(labels, pair_ids, preds)
        key = (metrics["pair_acc"], metrics["item_acc"], -abs(metrics["pY"] - 0.5))
        if best_key is None or key > best_key:
            best_thr = thr
            best_metrics = metrics
            best_key = key
    assert best_metrics is not None
    return best_thr, best_metrics


def quantile_grid(values: list[float], count: int = 9) -> list[float]:
    vals = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    if vals.size == 0:
        return []
    return sorted({float(np.quantile(vals, q)) for q in np.linspace(0.03, 0.97, count)})


def repair_preds(
    scores: np.ndarray,
    idxs: list[int],
    baseline: dict[int, int],
    low: float,
    high: float,
) -> dict[int, int]:
    out: dict[int, int] = {}
    for i in idxs:
        pred = baseline.get(i)
        if pred is None or not math.isfinite(float(scores[i])):
            continue
        score = float(scores[i])
        if pred == 1 and score < low:
            pred = 0
        elif pred == 0 and score > high:
            pred = 1
        out[i] = int(pred)
    return out


def tune_repair_thresholds(
    labels: np.ndarray,
    pair_ids: list[str],
    idxs: list[int],
    scores: np.ndarray,
    baseline: dict[int, int],
) -> tuple[tuple[float, float], dict[str, Any]]:
    yes_scores = [float(scores[i]) for i in idxs if baseline.get(i) == 1 and math.isfinite(float(scores[i]))]
    no_scores = [float(scores[i]) for i in idxs if baseline.get(i) == 0 and math.isfinite(float(scores[i]))]
    lows = [-math.inf, *quantile_grid(yes_scores)]
    highs = [math.inf, *quantile_grid(no_scores)]
    base_preds = {i: baseline[i] for i in idxs if i in baseline}
    best = (-math.inf, math.inf)
    best_metrics = pair_metrics(labels, pair_ids, base_preds)
    best_key = (best_metrics["pair_acc"], best_metrics["item_acc"], 0.0, -abs(best_metrics["pY"] - 0.5))
    for low in lows:
        for high in highs:
            preds = repair_preds(scores, idxs, baseline, low, high)
            metrics = pair_metrics(labels, pair_ids, preds)
            flips = sum(1 for i, pred in preds.items() if pred != baseline.get(i))
            flip_rate = flips / len(preds) if preds else 0.0
            key = (metrics["pair_acc"], metrics["item_acc"], -flip_rate, -abs(metrics["pY"] - 0.5))
            if key > best_key:
                best = (low, high)
                best_metrics = metrics
                best_key = key
    return best, best_metrics


def base_models() -> list[tuple[str, Any]]:
    return [
        (
            "logreg_C0.3",
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.3, max_iter=2000),
            ),
        ),
        (
            "logreg_C1.0",
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=2000),
            ),
        ),
        ("ridge_a1", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeClassifier(alpha=1.0))),
        (
            "gb_d1_n120",
            make_pipeline(
                SimpleImputer(strategy="median"),
                GradientBoostingClassifier(n_estimators=120, learning_rate=0.04, max_depth=1, random_state=61),
            ),
        ),
        (
            "gb_d2_n80",
            make_pipeline(
                SimpleImputer(strategy="median"),
                GradientBoostingClassifier(n_estimators=80, learning_rate=0.05, max_depth=2, random_state=67),
            ),
        ),
        (
            "gb_d1_cal180",
            make_pipeline(
                SimpleImputer(strategy="median"),
                GradientBoostingClassifier(n_estimators=180, learning_rate=0.035, max_depth=1, random_state=31),
            ),
        ),
        (
            "gb_d2_cal180",
            make_pipeline(
                SimpleImputer(strategy="median"),
                GradientBoostingClassifier(n_estimators=180, learning_rate=0.035, max_depth=2, random_state=31),
            ),
        ),
        (
            "gb_d3_cal180",
            make_pipeline(
                SimpleImputer(strategy="median"),
                GradientBoostingClassifier(n_estimators=180, learning_rate=0.035, max_depth=3, random_state=31),
            ),
        ),
    ]


@dataclass(frozen=True)
class Candidate:
    model_name: str
    model: Any
    branches: tuple[str, ...]
    mode: str

    @property
    def candidate_id(self) -> str:
        return f"{self.mode}__pool_{'_'.join(self.branches)}__{self.model_name}"


@dataclass
class MprcDataset:
    labels: np.ndarray
    pair_ids: list[str]
    folds: np.ndarray
    video_ids: list[str]
    raw_preds: dict[int, int]
    feature_sets: dict[tuple[str, ...], np.ndarray]
    feature_names: dict[tuple[str, ...], list[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class SelectionConfig:
    selector: str = "original"
    seed: int | None = 20260523
    selector_jitter_pp: float = 0.0

    def validate(self) -> None:
        if self.selector not in {"original", "stability"}:
            raise ValueError(f"unknown MPRC selector: {self.selector}")
        if self.selector_jitter_pp < 0:
            raise ValueError("selector_jitter_pp must be non-negative")


def text_stat(text_only: dict[str, Any] | None, key: str) -> float:
    if text_only is None:
        return float("nan")
    for prefix in ("expert", "text"):
        value = finite_float(text_only.get(f"{key}_{prefix}"))
        if math.isfinite(value):
            return value
    return finite_float(text_only.get(key))


def feature_vector_named(
    raw: dict[str, Any],
    branches: list[dict[str, Any]],
    text_only: dict[str, Any] | None = None,
    *,
    include_text: bool = False,
) -> tuple[list[str], list[float]]:
    raw_pred = yesno_to_int(raw.get("prediction_normalized"))
    raw_float = float(raw_pred) if raw_pred is not None else float("nan")
    names = [
        "av_pred",
        "av_margin",
        "av_yes_logit",
        "av_no_logit",
        "av_yes_prob",
        "av_no_prob",
        "av_entropy",
        "duration_sec",
        "n_video_frames_actual",
        "tokens_per_t",
    ]
    values = [
        raw_float,
        finite_float(raw.get("margin_expert")),
        finite_float(raw.get("yes_logit_expert")),
        finite_float(raw.get("no_logit_expert")),
        finite_float(raw.get("yes_prob_expert")),
        finite_float(raw.get("no_prob_expert")),
        finite_float(raw.get("entropy_expert")),
        finite_float(raw.get("duration_sec")),
        finite_float(raw.get("n_video_frames_actual")),
        finite_float(raw.get("tokens_per_t")),
    ]
    if include_text:
        text_pred = yesno_to_int((text_only or {}).get("prediction_normalized"))
        text_float = float(text_pred) if text_pred is not None else float("nan")
        text_margin = text_stat(text_only, "margin")
        names.extend([
            "text_pred",
            "text_margin",
            "text_yes_logit",
            "text_no_logit",
            "text_yes_prob",
            "text_no_prob",
            "text_entropy",
            "text_disagree",
            "text_margin_delta",
        ])
        values.extend([
            text_float,
            text_margin,
            text_stat(text_only, "yes_logit"),
            text_stat(text_only, "no_logit"),
            text_stat(text_only, "yes_prob"),
            text_stat(text_only, "no_prob"),
            text_stat(text_only, "entropy"),
            abs(text_float - raw_float) if math.isfinite(text_float) and math.isfinite(raw_float) else float("nan"),
            finite_float(raw.get("margin_expert")) - text_margin if math.isfinite(text_margin) else float("nan"),
        ])
    deltas: list[float] = []
    branch_margins: list[float] = []
    fused_margins: list[float] = []
    jsds: list[float] = []
    entropies: list[float] = []
    pred_yes: list[float] = []
    for row in branches:
        margin_expert = finite_float(row.get("margin_expert"))
        margin_branch = finite_float(row.get("margin_audio_main"))
        fused_margin = finite_float(row.get("fused_yes_logit")) - finite_float(row.get("fused_no_logit"))
        delta = margin_expert - margin_branch if math.isfinite(margin_expert) and math.isfinite(margin_branch) else float("nan")
        by = yesno_to_int(row.get("prediction_normalized"))
        by_float = float(by) if by is not None else float("nan")
        deltas.append(delta)
        branch_margins.append(margin_branch)
        fused_margins.append(fused_margin)
        jsds.append(finite_float(row.get("jsd_mean")))
        entropies.append(finite_float(row.get("entropy_mean")))
        pred_yes.append(by_float)
        branch = str(row.get("branch") or row.get("audio_main_name") or f"b{len(pred_yes)}")
        prefix = f"aud_{branch}"
        names.extend([
            f"{prefix}_margin",
            f"{prefix}_delta",
            f"{prefix}_signed_delta",
            f"{prefix}_fused_margin",
            f"{prefix}_yes_logit",
            f"{prefix}_no_logit",
            f"{prefix}_jsd",
            f"{prefix}_entropy",
            f"{prefix}_pred",
            f"{prefix}_disagree",
            f"{prefix}_gate",
            f"{prefix}_alpha",
        ])
        values.extend([
            margin_branch,
            delta,
            finite_float(row.get("signed_delta_audio_main")),
            fused_margin,
            finite_float(row.get("yes_logit_audio_main")),
            finite_float(row.get("no_logit_audio_main")),
            finite_float(row.get("jsd_mean")),
            finite_float(row.get("entropy_mean")),
            by_float,
            abs(by_float - raw_float) if math.isfinite(by_float) and math.isfinite(raw_float) else float("nan"),
            finite_float(row.get("gate_tripped")),
            finite_float(row.get("alpha_eff_mean")),
        ])
    for group, vals, include_absmax in [
        ("delta", deltas, True),
        ("margin", branch_margins, True),
        ("fused_margin", fused_margins, True),
        ("jsd", jsds, True),
        ("entropy", entropies, True),
        ("pred_yes", pred_yes, False),
    ]:
        for kind in ("mean", "std", "min", "max"):
            names.append(f"aud_{group}_{kind}")
            values.append(aggregate(vals, kind))
        if include_absmax:
            names.append(f"aud_{group}_absmax")
            values.append(aggregate(vals, "absmax"))
    names.append("aud_pred_yes_sum")
    values.append(sum(v for v in pred_yes if math.isfinite(v)))
    if raw_pred is None:
        names.append("aud_disagree_sum")
        values.append(float("nan"))
    else:
        names.append("aud_disagree_sum")
        values.append(sum(abs(v - float(raw_pred)) for v in pred_yes if math.isfinite(v)))
    return names, values


def feature_vector(
    raw: dict[str, Any],
    branches: list[dict[str, Any]],
    text_only: dict[str, Any] | None = None,
    *,
    include_text: bool = False,
) -> list[float]:
    return feature_vector_named(raw, branches, text_only, include_text=include_text)[1]


def feature_keep_mask(names: list[str], view: str) -> list[bool]:
    if view == "full":
        return [True] * len(names)
    if view == "no_audio":
        return [not name.startswith("aud_") for name in names]
    if view == "no_geo":
        geo_terms = ("margin", "logit", "prob", "delta", "fused")
        return [not any(term in name for term in geo_terms) for name in names]
    if view == "no_unc":
        unc_terms = ("entropy", "jsd", "prob")
        return [not any(term in name for term in unc_terms) for name in names]
    if view == "no_discrete":
        discrete_terms = ("_pred", "disagree", "gate", "alpha")
        return [not any(term in name for term in discrete_terms) for name in names]
    if view == "continuous_audio":
        discrete_terms = ("_pred", "disagree", "gate", "alpha")
        return [not any(term in name for term in discrete_terms) for name in names]
    raise ValueError(f"unknown feature view: {view}")


def build_dataset(
    annotation_rows: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    *,
    max_k: int,
    branch_names: tuple[str, ...] = BRANCHES,
    feature_view: str = "full",
    include_text: bool = False,
) -> MprcDataset:
    by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for row in prediction_rows:
        by_key[(int(row["dataset_index"]), str(row["method"]))] = row

    kept: list[int] = []
    labels: list[int] = []
    pair_ids: list[str] = []
    folds: list[int] = []
    video_ids: list[str] = []
    raw_preds: dict[int, int] = {}
    for old_i, ann in enumerate(annotation_rows):
        raw = by_key.get((old_i, "raw"))
        if raw is None:
            continue
        if any((old_i, f"branch_{b}") not in by_key for b in branch_names):
            continue
        label = yesno_to_int(ann.get("answer"))
        raw_pred = yesno_to_int(raw.get("prediction_normalized"))
        if label is None or raw_pred is None:
            continue
        new_i = len(kept)
        kept.append(old_i)
        labels.append(label)
        pair_ids.append(str(ann.get("pair_id")))
        video_id = str(ann.get("video_id", ""))
        video_ids.append(video_id)
        folds.append(stable_fold(video_id))
        raw_preds[new_i] = raw_pred

    subsets: list[tuple[str, ...]] = [()] if max_k == 0 else []
    for size in range(1, max_k + 1):
        subsets.extend(tuple(combo) for combo in itertools.combinations(branch_names, size))

    feature_sets: dict[tuple[str, ...], np.ndarray] = {}
    feature_names: dict[tuple[str, ...], list[str]] = {}
    for subset in subsets:
        rows: list[list[float]] = []
        kept_names: list[str] | None = None
        for old_i in kept:
            raw = by_key[(old_i, "raw")]
            text_only = by_key.get((old_i, "text_only"))
            brows = [by_key[(old_i, f"branch_{b}")] for b in subset]
            names, vals = feature_vector_named(raw, brows, text_only, include_text=include_text)
            mask = feature_keep_mask(names, feature_view)
            if kept_names is None:
                kept_names = [name for name, keep in zip(names, mask) if keep]
            rows.append([val for val, keep in zip(vals, mask) if keep])
        feature_sets[subset] = np.asarray(rows, dtype=float)
        feature_names[subset] = kept_names or []

    return MprcDataset(
        labels=np.asarray(labels, dtype=int),
        pair_ids=pair_ids,
        folds=np.asarray(folds, dtype=int),
        video_ids=video_ids,
        raw_preds=raw_preds,
        feature_sets=feature_sets,
        feature_names=feature_names,
    )


def fold_pair_std_pp(
    labels: np.ndarray,
    pair_ids: list[str],
    folds: np.ndarray,
    idxs: list[int],
    preds: dict[int, int],
) -> float:
    vals: list[float] = []
    for fold in sorted(set(int(folds[i]) for i in idxs)):
        fold_idxs = [i for i in idxs if int(folds[i]) == fold]
        metrics = pair_metrics(labels, pair_ids, {i: preds[i] for i in fold_idxs if i in preds})
        if metrics["pairs"]:
            vals.append(100.0 * metrics["pair_acc"])
    return statistics.pstdev(vals) if len(vals) > 1 else 0.0


def video_fold_audit(ds: MprcDataset) -> dict[str, Any]:
    video_folds: dict[str, set[int]] = defaultdict(set)
    pair_folds: dict[str, set[int]] = defaultdict(set)
    fold_rows: Counter[int] = Counter()
    fold_pairs: dict[int, set[str]] = defaultdict(set)
    fold_videos: dict[int, set[str]] = defaultdict(set)
    for i, fold_raw in enumerate(ds.folds):
        fold = int(fold_raw)
        video_id = ds.video_ids[i]
        pair_id = ds.pair_ids[i]
        video_folds[video_id].add(fold)
        pair_folds[pair_id].add(fold)
        fold_rows[fold] += 1
        fold_pairs[fold].add(pair_id)
        fold_videos[fold].add(video_id)
    return {
        "rows": int(len(ds.labels)),
        "pairs": int(len(set(ds.pair_ids))),
        "videos": int(len(set(ds.video_ids))),
        "split_videos": int(sum(1 for folds in video_folds.values() if len(folds) > 1)),
        "split_pairs": int(sum(1 for folds in pair_folds.values() if len(folds) > 1)),
        "fold_row_counts": {str(k): int(fold_rows[k]) for k in sorted(fold_rows)},
        "fold_pair_counts": {str(k): int(len(fold_pairs[k])) for k in sorted(fold_pairs)},
        "fold_video_counts": {str(k): int(len(fold_videos[k])) for k in sorted(fold_videos)},
    }


def fit_scores(model: Any, x: np.ndarray, y: np.ndarray, train: list[int], test: list[int]) -> np.ndarray:
    fitted = clone(model)
    fitted.fit(x[train], y[train])
    return model_score(fitted, x[test])


def evaluate_candidate(ds: MprcDataset, cand: Candidate) -> tuple[list[dict[str, Any]], dict[int, int]]:
    x = ds.feature_sets[cand.branches]
    y = ds.labels
    all_preds: dict[int, int] = {}
    fold_rows: list[dict[str, Any]] = []
    for outer_fold in sorted(set(int(x) for x in ds.folds)):
        train = [i for i, f in enumerate(ds.folds) if int(f) != outer_fold]
        test = [i for i, f in enumerate(ds.folds) if int(f) == outer_fold]
        if not train or len(set(int(y[i]) for i in train)) < 2:
            preds = {i: ds.raw_preds[i] for i in test if i in ds.raw_preds}
            inner_raw = {i: ds.raw_preds[i] for i in train if i in ds.raw_preds}
            inner_metrics = pair_metrics(y, ds.pair_ids, inner_raw)
            inner_pair_std = fold_pair_std_pp(y, ds.pair_ids, ds.folds, train, inner_raw)
            test_metrics = pair_metrics(y, ds.pair_ids, preds)
            all_preds.update(preds)
            fold_rows.append({
                "candidate_id": cand.candidate_id,
                "fold": outer_fold,
                "mode": cand.mode,
                "classifier": cand.model_name,
                "branches": ",".join(cand.branches),
                "branch_count": len(cand.branches),
                "inner_pair_acc": 100.0 * inner_metrics["pair_acc"],
                "inner_pair_std": inner_pair_std,
                "inner_item_acc": 100.0 * inner_metrics["item_acc"],
                "inner_pY": 100.0 * inner_metrics["pY"],
                "test_pairs": test_metrics["pairs"],
                "test_pair_acc": 100.0 * test_metrics["pair_acc"],
                "test_item_acc": 100.0 * test_metrics["item_acc"],
                "test_pY": 100.0 * test_metrics["pY"],
                "threshold": "",
                "low": "",
                "high": "",
            })
            continue
        inner_scores = np.full(len(y), np.nan, dtype=float)
        for inner_fold in sorted(set(int(ds.folds[i]) for i in train)):
            inner_train = [i for i in train if int(ds.folds[i]) != inner_fold]
            inner_val = [i for i in train if int(ds.folds[i]) == inner_fold]
            if not inner_train or len(set(int(y[i]) for i in inner_train)) < 2:
                continue
            inner_scores[inner_val] = fit_scores(cand.model, x, y, inner_train, inner_val)

        if cand.mode == "full":
            threshold, inner_metrics = tune_threshold(y, ds.pair_ids, train, inner_scores)
            inner_preds = {i: int(inner_scores[i] >= threshold) for i in train if math.isfinite(float(inner_scores[i]))}
            inner_pair_std = fold_pair_std_pp(y, ds.pair_ids, ds.folds, train, inner_preds)
            test_scores = fit_scores(cand.model, x, y, train, test)
            preds = {i: int(score >= threshold) for i, score in zip(test, test_scores)}
            low = high = ""
        elif cand.mode == "repair":
            (low, high), inner_metrics = tune_repair_thresholds(y, ds.pair_ids, train, inner_scores, ds.raw_preds)
            inner_preds = repair_preds(inner_scores, train, ds.raw_preds, low, high)
            inner_pair_std = fold_pair_std_pp(y, ds.pair_ids, ds.folds, train, inner_preds)
            test_scores = fit_scores(cand.model, x, y, train, test)
            score_vec = np.full(len(y), np.nan, dtype=float)
            for i, score in zip(test, test_scores):
                score_vec[i] = score
            preds = repair_preds(score_vec, test, ds.raw_preds, low, high)
            threshold = ""
        else:
            raise ValueError(cand.mode)

        all_preds.update(preds)
        test_metrics = pair_metrics(y, ds.pair_ids, preds)
        fold_rows.append({
            "candidate_id": cand.candidate_id,
            "fold": outer_fold,
            "mode": cand.mode,
            "classifier": cand.model_name,
            "branches": ",".join(cand.branches),
            "branch_count": len(cand.branches),
            "inner_pair_acc": 100.0 * inner_metrics["pair_acc"],
            "inner_pair_std": inner_pair_std,
            "inner_item_acc": 100.0 * inner_metrics["item_acc"],
            "inner_pY": 100.0 * inner_metrics["pY"],
            "test_pairs": test_metrics["pairs"],
            "test_pair_acc": 100.0 * test_metrics["pair_acc"],
            "test_item_acc": 100.0 * test_metrics["item_acc"],
            "test_pY": 100.0 * test_metrics["pY"],
            "threshold": threshold,
            "low": low,
            "high": high,
        })
    return fold_rows, all_preds


def train_select_mprc(
    ds: MprcDataset,
    *,
    selector: str = "original",
    seed: int | None = 20260523,
    selector_jitter_pp: float = 0.0,
    candidate_modes: tuple[str, ...] = ("full", "repair"),
) -> tuple[dict[int, int], list[dict[str, Any]], list[dict[str, Any]]]:
    config = SelectionConfig(selector=selector, seed=seed, selector_jitter_pp=selector_jitter_pp)
    config.validate()
    candidates = [
        Candidate(model_name, model, subset, mode)
        for subset in sorted(ds.feature_sets, key=lambda x: (len(x), x))
        for model_name, model in base_models()
        for mode in candidate_modes
    ]
    folds_by_id: dict[str, list[dict[str, Any]]] = {}
    preds_by_id: dict[str, dict[int, int]] = {}
    n_jobs = int(os.environ.get("MPRC_N_JOBS", "1"))
    if n_jobs > 1 and Parallel is not None and delayed is not None:
        evaluated = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(evaluate_candidate)(ds, cand) for cand in candidates
        )
    else:
        evaluated = [evaluate_candidate(ds, cand) for cand in candidates]
    for cand, (fold_rows, preds) in zip(candidates, evaluated):
        folds_by_id[cand.candidate_id] = fold_rows
        preds_by_id[cand.candidate_id] = preds

    def selector_score_pp(row: dict[str, Any]) -> float:
        pair_acc = float(row["inner_pair_acc"])
        if config.selector == "stability":
            return pair_acc - float(row.get("inner_pair_std", 0.0) or 0.0)
        return pair_acc

    rng = np.random.default_rng(config.seed) if config.selector_jitter_pp > 0 else None

    selected: dict[int, int] = {}
    selection_rows: list[dict[str, Any]] = []
    for fold in sorted(set(int(x) for x in ds.folds)):
        test = [i for i, f in enumerate(ds.folds) if int(f) == fold]
        train = [i for i, f in enumerate(ds.folds) if int(f) != fold]
        baseline_preds = {i: ds.raw_preds[i] for i in train if i in ds.raw_preds}
        baseline_inner = pair_metrics(ds.labels, ds.pair_ids, baseline_preds)
        baseline_std = fold_pair_std_pp(ds.labels, ds.pair_ids, ds.folds, train, baseline_preds)
        baseline_row = {
            "inner_pair_acc": 100.0 * baseline_inner["pair_acc"],
            "inner_pair_std": baseline_std,
            "inner_item_acc": 100.0 * baseline_inner["item_acc"],
            "inner_pY": 100.0 * baseline_inner["pY"],
            "branch_count": 0,
        }
        baseline_score = selector_score_pp(baseline_row)
        baseline_jitter = float(rng.normal(0.0, config.selector_jitter_pp)) if rng is not None else 0.0
        best_id = "raw"
        best_key = (
            baseline_score + baseline_jitter,
            100.0 * baseline_inner["item_acc"],
            -abs(100.0 * baseline_inner["pY"] - 50.0),
            0.0,
        )
        best_row: dict[str, Any] | None = None
        best_score = baseline_score
        best_jitter = baseline_jitter
        for cid, rows in folds_by_id.items():
            row = next(r for r in rows if int(r["fold"]) == fold)
            row_score = selector_score_pp(row)
            row_jitter = float(rng.normal(0.0, config.selector_jitter_pp)) if rng is not None else 0.0
            item_acc = float(row["inner_item_acc"])
            p_y = float(row["inner_pY"])
            key = (row_score + row_jitter, item_acc, -abs(p_y - 50.0), -float(row["branch_count"]))
            if key > best_key:
                best_id = cid
                best_key = key
                best_row = row
                best_score = row_score
                best_jitter = row_jitter
        if best_id == "raw":
            fold_preds = {i: ds.raw_preds[i] for i in test if i in ds.raw_preds}
            selection_rows.append({
                "fold": fold,
                "selected": "raw",
                "branches": "",
                "branch_count": 0,
                "mode": "fixed",
                "classifier": "raw",
                "selector": config.selector,
                "selector_score": best_score,
                "selector_jitter": best_jitter,
                "inner_pair_acc": 100.0 * baseline_inner["pair_acc"],
                "inner_pair_std": baseline_std,
                "inner_item_acc": 100.0 * baseline_inner["item_acc"],
                "inner_pY": 100.0 * baseline_inner["pY"],
            })
        else:
            fold_preds = {i: preds_by_id[best_id][i] for i in test if i in preds_by_id[best_id]}
            assert best_row is not None
            selection_rows.append({
                "fold": fold,
                "selected": best_id,
                "branches": best_row["branches"],
                "branch_count": best_row["branch_count"],
                "mode": best_row["mode"],
                "classifier": best_row["classifier"],
                "selector": config.selector,
                "selector_score": best_score,
                "selector_jitter": best_jitter,
                "inner_pair_acc": best_row["inner_pair_acc"],
                "inner_pair_std": best_row.get("inner_pair_std", 0.0),
                "inner_item_acc": best_row["inner_item_acc"],
                "inner_pY": best_row["inner_pY"],
            })
        selected.update(fold_preds)

    all_fold_rows = [row for rows in folds_by_id.values() for row in rows]
    return selected, selection_rows, all_fold_rows
