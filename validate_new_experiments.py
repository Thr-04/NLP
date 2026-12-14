"""Recompute key published numbers and verify frozen diagnostics."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from train_tfidf import metric_summary

BASE=Path(__file__).resolve().parent


def main():
    root=BASE/'artifacts'
    suite_file=root/'robustness/challenge_v1.jsonl'
    manifest=json.loads((root/'robustness/challenge_manifest.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(suite_file.read_bytes()).hexdigest()==manifest['sha256']
    cases=pd.read_json(suite_file,lines=True)
    assert len(cases)==160 and cases.id.is_unique and cases.label.value_counts().to_dict()=={1:80,0:80}
    assert (cases.groupby('category').size()==20).all()
    for name in ['tfidf','bert_seed42','bert_seed2024','bert_seed2025']:
        result=json.loads((root/f'robustness/results_{name}.json').read_text(encoding='utf-8'))
        rows=pd.read_csv(root/f'robustness/challenge_predictions_{name}.csv')
        assert len(rows)==160 and rows.id.is_unique
        assert abs(rows.correct.mean()-result['probe_metrics']['accuracy'])<1e-12
        assert abs(rows.joint_correct.mean()-result['probe_joint_accuracy'])<1e-12
        order=pd.read_csv(root/f'robustness/order_predictions_{name}.csv')
        assert len(order)==4316 and order.id.is_unique
        assert (order.forward_label!=order.swapped_label).sum()==result['order_swap']['label_flips']
        for prefix,key in [('forward','forward_metrics'),('swapped','swapped_metrics')]:
            recalculated=metric_summary(order.label.to_numpy(),order[prefix+'_label'].to_numpy())
            for metric,value in recalculated.items():assert abs(value-result['order_swap'][key][metric])<1e-12
        if name=='tfidf':assert result['order_swap']['label_flips']==0
    seeds=pd.read_csv(root/'multiseed/seed_results.csv')
    aggregate=pd.read_csv(root/'multiseed/aggregate_metrics.csv')
    assert set(seeds.seed)=={42,2024,2025} and len(seeds)==3
    for row in aggregate.itertuples():
        values=seeds[row.metric].to_numpy()
        assert abs(values.mean()-row.mean)<1e-12
        assert abs(values.std(ddof=1)-row.sample_std)<1e-12
    review=pd.read_csv(root/'robustness/challenge_review.csv',keep_default_na=False)
    assert len(review)==160
    assert all((review[key]=='').all() for key in ['reviewer_1_label','reviewer_2_label','adjudicated_label'])
    report=(root/'stability_analysis/robustness_stability_report.html').read_text(encoding='utf-8')
    assert report.count('data:image/png;base64,')==4
    assert '独立双人标注' in report and 'ddof=1' in report
    checks={'status':'passed','frozen_suite_sha256':manifest['sha256'],'models_evaluated':4,
            'challenge_cases':160,'order_cases_per_model':4316,'training_seeds':[42,2024,2025],
            'sample_std_recomputed':True,'human_double_annotation':'pending, not claimed complete'}
    (root/'stability_analysis/verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS: independently recomputed diagnostic metrics, seed mean/std, frozen labels, and report completeness')


if __name__=='__main__':main()
