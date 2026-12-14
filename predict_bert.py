"""Predict a question pair with the fine-tuned local BERT model."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path(__file__).resolve().parent / 'artifacts/bert/best_model')
    parser.add_argument('--sentence1', required=True)
    parser.add_argument('--sentence2', required=True)
    args = parser.parse_args()
    if not args.sentence1.strip() or not args.sentence2.strip():
        parser.error('Both sentences must be non-empty')
    config = json.loads((args.model / 'decision_threshold.json').read_text(encoding='utf-8'))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=True, use_safetensors=True).to(device).eval()
    inputs = tokenizer(args.sentence1.strip(), args.sentence2.strip(), truncation=True, max_length=config['max_length'], return_tensors='pt').to(device)
    with torch.inference_mode():
        score = float(model(**inputs).logits.softmax(dim=-1)[0, 1].cpu())
    print(json.dumps({'label': int(score >= config['threshold']), 'match_score': score,
                      'threshold': config['threshold'], 'device': device,
                      'note': 'Model score is not a calibrated correctness probability.'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
