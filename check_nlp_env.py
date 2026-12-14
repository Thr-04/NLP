"""Verify the local NLP environment without downloading pretrained weights."""
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import torch
from transformers import BertConfig, BertForSequenceClassification, Trainer, TrainingArguments
from accelerate import Accelerator


def main():
    root = Path(__file__).resolve().parent
    packages = [
        'torch', 'transformers', 'accelerate', 'datasets', 'evaluate',
        'numpy', 'scipy', 'scikit-learn', 'joblib', 'pandas',
        'matplotlib', 'seaborn', 'safetensors', 'ipykernel',
    ]
    report = {
        'python': platform.python_version(),
        'executable': sys.executable,
        'packages': {name: importlib.metadata.version(name) for name in packages},
        'cuda_available': torch.cuda.is_available(),
        'torch_cuda_runtime': torch.version.cuda,
    }
    if not report['cuda_available']:
        raise RuntimeError('CUDA is unavailable; GPU environment check failed.')
    report['gpu'] = torch.cuda.get_device_name(0)
    report['gpu_memory_gib'] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    torch.manual_seed(42)
    device = torch.device('cuda')
    matrix = torch.randn(128, 128, device=device)
    assert torch.isfinite(matrix @ matrix.T).all()
    config = BertConfig(
        vocab_size=128, hidden_size=64, num_hidden_layers=2,
        num_attention_heads=4, intermediate_size=128,
        max_position_embeddings=128, num_labels=2,
    )
    model = BertForSequenceClassification(config).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    scaler = torch.amp.GradScaler('cuda')
    batch = {
        'input_ids': torch.randint(0, 128, (2, 32), device=device),
        'attention_mask': torch.ones(2, 32, dtype=torch.long, device=device),
        'token_type_ids': torch.cat([
            torch.zeros(2, 16, dtype=torch.long, device=device),
            torch.ones(2, 16, dtype=torch.long, device=device),
        ], dim=1),
        'labels': torch.tensor([0, 1], device=device),
    }
    before = model.classifier.weight.detach().clone()
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        output = model(**batch)
    assert torch.isfinite(output.loss)
    scaler.scale(output.loss).backward()
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize()
    assert not torch.equal(before, model.classifier.weight.detach())
    report['cuda_matrix_test'] = 'passed'
    report['tiny_random_bert_fp16_training_step'] = 'passed'
    report['tiny_random_bert_loss'] = float(output.loss.detach().cpu())
    report['trainer_import'] = 'passed'
    report['accelerator_device'] = str(Accelerator().device)
    # Verify the old TF-IDF model loads in the new isolated environment too.
    model_file = root / 'artifacts' / 'tfidf' / 'model.joblib'
    if model_file.exists():
        import joblib
        import numpy as np
        bundle = joblib.load(model_file)
        vector = bundle['vectorizer'].transform(['花呗怎么还款'])
        similarity = float(np.asarray(vector.multiply(vector).sum(axis=1)).ravel()[0])
        assert abs(similarity - 1) < 1e-5
        report['existing_tfidf_model_load'] = 'passed'
    report['note'] = 'Synthetic tiny random BERT test only; no pretrained model downloaded or AFQMC fine-tuning performed.'
    output_dir = root / 'artifacts'
    output_dir.mkdir(exist_ok=True)
    (output_dir / 'environment_check.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
