"""Train a Chinese question-matching baseline: character TF-IDF + cosine.

Run `python train_tfidf.py --help` for options. No network or GPU required.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent


def load_records(path: Path, require_labels: bool = True) -> list[dict]:
    """Read AFQMC JSON Lines, validating rather than silently dropping rows."""
    records = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError("each row must be a JSON object")
                for field in ("sentence1", "sentence2"):
                    if not isinstance(raw.get(field), str) or not raw[field].strip():
                        raise ValueError(f"{field} must be a non-empty string")
                label = raw.get("label")
                if label is not None and str(label) not in ("0", "1"):
                    raise ValueError("label must be 0 or 1")
                if require_labels and label is None:
                    raise ValueError("missing label")
                records.append({
                    "id": raw.get("id", line_number - 1),
                    "sentence1": raw["sentence1"].strip(),
                    "sentence2": raw["sentence2"].strip(),
                    "label": None if label is None else int(label),
                })
            except (json.JSONDecodeError, ValueError, TypeError) as error:
                raise ValueError(f"{path}, line {line_number}: {error}") from error
    if not records:
        raise ValueError(f"No records in {path}")
    return records


def pair_key(row: dict) -> tuple[str, str]:
    # A/B and B/A belong to the same pair; only strip outer whitespace.
    return tuple(sorted((row["sentence1"], row["sentence2"])))


def prepare_training(records: list[dict], evaluation: list[dict]):
    """Deduplicate train, remove conflicting train groups and held-out overlap.

    Held-out labels are never consulted. Evaluation rows are kept unchanged.
    """
    held_out_keys = {pair_key(row) for row in evaluation}
    groups = defaultdict(list)
    for row in records:
        groups[pair_key(row)].append(row)
    cleaned = []
    stats = Counter(raw_train_rows=len(records))
    for key, group in groups.items():
        if key in held_out_keys:
            stats["held_out_overlap_rows_removed"] += len(group)
        elif len({row["label"] for row in group}) != 1:
            stats["conflicting_train_pairs_removed"] += 1
            stats["conflicting_train_rows_removed"] += len(group)
        else:
            cleaned.append(group[0])
            stats["duplicate_train_rows_removed"] += len(group) - 1
    stats["clean_train_rows"] = len(cleaned)
    return cleaned, dict(stats)


def cosine_scores(vectorizer, records: list[dict], batch_size: int = 2048):
    """L2-normalized sparse row dot products; never build an N x N matrix."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    scores = []
    for offset in range(0, len(records), batch_size):
        batch = records[offset:offset + batch_size]
        left = vectorizer.transform([row["sentence1"] for row in batch])
        right = vectorizer.transform([row["sentence2"] for row in batch])
        scores.append(np.asarray(left.multiply(right).sum(axis=1)).ravel())
    return np.clip(np.concatenate(scores) if scores else np.array([]), 0, 1)


def metric_summary(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label=1, zero_division=0
    )
    macro_f1 = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], average="macro", zero_division=0
    )[2]
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_match": float(precision),
        "recall_match": float(recall),
        "f1_match": float(f1),
        "macro_f1": float(macro_f1),
    }


def choose_threshold(labels, scores):
    """Search fixed thresholds on validation only; predict 1 when score >= t."""
    curve = []
    for threshold in np.linspace(0.0, 1.0, 201):
        curve.append({
            "threshold": float(threshold),
            **metric_summary(labels, (scores >= threshold).astype(int)),
        })
    # Deterministic ties: accuracy, then distance from 0.5, then higher threshold.
    best = max(curve, key=lambda row: (
        row["macro_f1"], row["accuracy"], -abs(row["threshold"] - .5),
        row["threshold"],
    ))
    return best["threshold"], curve


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fields=None):
    if fields is None:
        fields = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_predictions(path: Path, records, scores, threshold):
    rows = [{
        "id": row["id"], "sentence1": row["sentence1"],
        "sentence2": row["sentence2"], "true_label": row["label"],
        "pred_label": int(score >= threshold), "match_score": float(score),
    } for row, score in zip(records, scores)]
    write_csv(path, rows, [
        "id", "sentence1", "sentence2", "true_label", "pred_label", "match_score"
    ])
    return rows


def evaluate(records, scores, threshold):
    labels = np.array([row["label"] for row in records], dtype=int)
    predictions = (scores >= threshold).astype(int)
    return {
        "n_samples": len(records),
        "label_counts": dict(Counter(str(label) for label in labels)),
        **metric_summary(labels, predictions),
        "confusion_matrix_labels": [0, 1],
        "confusion_matrix_rows_true_columns_predicted": confusion_matrix(
            labels, predictions, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            labels, predictions, labels=[0, 1],
            target_names=["not_match", "match"], output_dict=True, zero_division=0,
        ),
        "always_predict_0": metric_summary(labels, np.zeros(len(labels), dtype=int)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "afqmc_public")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "artifacts" / "tfidf")
    parser.add_argument("--validation-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ngram-min", type=int, default=1)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--max-features", type=int, default=100000)
    args = parser.parse_args()
    if not 0 < args.validation_size < 1:
        parser.error("--validation-size must be between 0 and 1")
    if not 1 <= args.ngram_min <= args.ngram_max:
        parser.error("require 1 <= ngram-min <= ngram-max")
    if args.min_df < 1 or args.max_features < 1:
        parser.error("--min-df and --max-features must be positive")

    source = args.data_dir.resolve()
    output = args.output_dir.resolve()
    print(f"[1/5] Reading data: {source}", flush=True)
    raw_train = load_records(source / "train.json")
    evaluation = load_records(source / "dev.json")
    cleaned, cleaning_stats = prepare_training(raw_train, evaluation)
    if Counter(row["label"] for row in cleaned).keys() != {0, 1}:
        raise ValueError("Clean training data must contain both labels 0 and 1")
    train, validation = train_test_split(
        cleaned, test_size=args.validation_size, random_state=args.seed,
        stratify=[row["label"] for row in cleaned],
    )
    print(f"Train={len(train)}, validation={len(validation)}, held-out dev={len(evaluation)}")
    print(f"Cleaning: {cleaning_stats}")
    print("[2/5] Fitting character TF-IDF on training text only...", flush=True)
    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(args.ngram_min, args.ngram_max),
        min_df=args.min_df, max_features=args.max_features,
        sublinear_tf=True, norm="l2", lowercase=False, dtype=np.float32,
    )
    # Keep the text occurrences in training pairs as the document population.
    vectorizer.fit([text for row in train for text in (row["sentence1"], row["sentence2"])])
    print(f"Features={len(vectorizer.vocabulary_)}")
    print("[3/5] Selecting threshold on internal validation (Macro-F1)...", flush=True)
    validation_scores = cosine_scores(vectorizer, validation)
    threshold, curve = choose_threshold(
        np.array([row["label"] for row in validation]), validation_scores
    )
    print(f"Selected threshold={threshold:.3f}")
    print("[4/5] Evaluating held-out official dev...", flush=True)
    evaluation_scores = cosine_scores(vectorizer, evaluation)
    results = {
        "protocol": "official train -> deduplicate -> stratified train/validation; official dev is local final test; official test is prediction only",
        "threshold_selection": "201 fixed thresholds in [0,1], step 0.005; maximize validation Macro-F1",
        "threshold": threshold,
        "cleaning": cleaning_stats,
        "validation": evaluate(validation, validation_scores, threshold),
        "local_test_official_dev": evaluate(evaluation, evaluation_scores, threshold),
    }
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format_version": 1, "method": "char_tfidf_cosine",
        "feature_count": len(vectorizer.vocabulary_),
        "training_config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "numpy": np.__version__, "joblib": joblib.__version__},
    }
    joblib.dump({"vectorizer": vectorizer, "threshold": threshold, "metadata": metadata}, output / "model.joblib")
    write_csv(output / "threshold_search.csv", curve)
    export_predictions(output / "validation_predictions.csv", validation, validation_scores, threshold)
    rows = export_predictions(output / "dev_predictions.csv", evaluation, evaluation_scores, threshold)
    write_csv(output / "dev_errors.csv", [row for row in rows if row["true_label"] != row["pred_label"]], list(rows[0]))
    split_rows = [
        {"source": origin, "id": row["id"], "split": split}
        for origin, split, records in [
            ("train.json", "train", train), ("train.json", "validation", validation),
            ("dev.json", "local_test", evaluation),
        ] for row in records
    ]
    write_csv(output / "split_manifest.csv", split_rows)
    write_json(output / "run_config.json", metadata)
    print("[5/5] Predicting official test if present...", flush=True)
    test_path = source / "test.json"
    if test_path.exists():
        test_records = load_records(test_path, require_labels=False)
        test_scores = cosine_scores(vectorizer, test_records)
        export_predictions(output / "test_predictions.csv", test_records, test_scores, threshold)
        # CLUE-style prediction-only file; no accuracy is computed without labels.
        with (output / "test_predictions.jsonl").open("w", encoding="utf-8") as stream:
            for row, score in zip(test_records, test_scores):
                stream.write(json.dumps({"id": row["id"], "label": str(int(score >= threshold))}, ensure_ascii=False) + "\n")
        results["official_test_prediction_rows"] = len(test_records)
    write_json(output / "metrics.json", results)
    lines = [
        "TF-IDF + cosine similarity baseline", "",
        f"Threshold selected on internal validation: {threshold:.3f}",
        f"Fit rows: {len(train)}; validation: {len(validation)}; local test (official dev): {len(evaluation)}",
        "The TF-IDF vectorizer is NOT refit after threshold selection.",
        "Cosine scores are NOT calibrated probabilities.", "",
    ]
    for key in ("validation", "local_test_official_dev"):
        lines.append(key)
        for metric in ("accuracy", "precision_match", "recall_match", "f1_match", "macro_f1"):
            lines.append(f"  {metric}: {results[key][metric]:.6f}")
        lines.append(f"  confusion matrix [[TN, FP], [FN, TP]]: {results[key]['confusion_matrix_rows_true_columns_predicted']}")
        lines.append("")
    report = "\n".join(lines)
    (output / "report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved model, metrics, predictions and split manifest to: {output}")


if __name__ == "__main__":
    main()
