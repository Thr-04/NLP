"""Load the saved TF-IDF baseline for a question pair or AFQMC JSONL file."""
import argparse
import json
from pathlib import Path

import joblib

from train_tfidf import BASE_DIR, cosine_scores, export_predictions, load_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=BASE_DIR / "artifacts" / "tfidf" / "model.joblib")
    parser.add_argument("--sentence1")
    parser.add_argument("--sentence2")
    parser.add_argument("--input", type=Path, help="AFQMC-style JSON Lines, labels optional")
    parser.add_argument("--output", type=Path, help="Output CSV; required with --input")
    args = parser.parse_args()
    if args.input:
        if args.sentence1 is not None or args.sentence2 is not None:
            parser.error("use either --input or --sentence1/--sentence2")
        if args.output is None:
            parser.error("--input requires --output")
        records = load_records(args.input, require_labels=False)
    else:
        if not args.sentence1 or not args.sentence1.strip() or not args.sentence2 or not args.sentence2.strip():
            parser.error("provide both non-empty --sentence1 and --sentence2, or use --input")
        records = [{"id": 0, "sentence1": args.sentence1.strip(),
                    "sentence2": args.sentence2.strip(), "label": None}]
    # Only load joblib files you created or otherwise trust.
    bundle = joblib.load(args.model)
    if bundle.get("metadata", {}).get("format_version") != 1:
        raise ValueError("Unsupported model file format")
    threshold = float(bundle["threshold"])
    scores = cosine_scores(bundle["vectorizer"], records)
    if args.input:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        export_predictions(args.output, records, scores, threshold)
        print(f"Saved {len(records)} predictions to {args.output.resolve()}")
    else:
        print(json.dumps({
            "sentence1": records[0]["sentence1"], "sentence2": records[0]["sentence2"],
            "pred_label": int(scores[0] >= threshold),
            "result": "语义匹配" if scores[0] >= threshold else "语义不匹配",
            "cosine_score": float(scores[0]), "threshold": threshold,
            "note": "余弦相似度不是正确概率；本方法主要衡量字符重合。",
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
