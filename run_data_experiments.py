"""Preset 10%/30% training-data experiments; keep validation/test untouched."""
import json
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from data_subsets import select_fraction
from train_bert import saved_splits
from train_tfidf import choose_threshold, cosine_scores, evaluate, write_csv, write_json

BASE = Path(__file__).resolve().parent
ROOT = BASE / 'artifacts/experiments'


def main():
    ROOT.mkdir(exist_ok=True)
    splits = saved_splits(BASE / 'afqmc_public', BASE / 'artifacts/tfidf/split_manifest.csv')
    summary = []
    for fraction in (0.1, 0.3, 1.0):
        rows = select_fraction(splits['train'], fraction)
        for model in ('tfidf', 'bert'):
            folder = BASE / 'artifacts' / model if fraction == 1 else ROOT / f'{model}_{int(fraction*100)}pct'
            metrics_file = folder / 'metrics.json'
            if not metrics_file.exists():
                if model == 'bert':
                    command = [sys.executable, '-u', '-X', 'utf8', str(BASE/'train_bert.py'),
                               '--train-fraction', str(fraction), '--output-dir', str(folder)]
                    print('RUN:', command, flush=True)
                    with (ROOT/f'bert_{int(fraction*100)}pct.log').open('w', encoding='utf-8') as log:
                        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                   text=True, encoding='utf-8', errors='replace')
                        for line in process.stdout:
                            log.write(line); log.flush()
                            if 'PROGRESS' in line or 'COMPLETE' in line or 'Error' in line:
                                print(line.rstrip(), flush=True)
                        if process.wait():
                            raise RuntimeError(f'Experiment failed; see log: {folder}')
                else:
                    folder.mkdir(exist_ok=True)
                    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1,2), min_df=2,
                                                max_features=100000, sublinear_tf=True, norm='l2',
                                                lowercase=False, dtype=np.float32)
                    vectorizer.fit([text for row in rows for text in (row['sentence1'],row['sentence2'])])
                    val_scores = cosine_scores(vectorizer, splits['validation'])
                    threshold, curve = choose_threshold(np.array([r['label'] for r in splits['validation']]), val_scores)
                    test_scores = cosine_scores(vectorizer, splits['local_test'])
                    write_json(metrics_file, {'threshold':threshold, 'validation':evaluate(splits['validation'],val_scores,threshold),
                                             'local_test_official_dev':evaluate(splits['local_test'],test_scores,threshold)})
                    write_csv(folder/'threshold_search.csv',curve)
                    joblib.dump({'vectorizer':vectorizer,'threshold':threshold,'metadata':{'format_version':1}},folder/'model.joblib')
                    write_csv(folder/'training_subset.csv',[{'id':r['id'],'label':r['label']} for r in rows])
            metrics = json.loads(metrics_file.read_text(encoding='utf-8'))
            summary.append({'model':model,'fraction':fraction,'n_train':len(rows), 'seed':42,
                            'threshold':metrics['threshold'],
                            **{key:metrics['local_test_official_dev'][key] for key in ('accuracy','f1_match','macro_f1')},
                            'validation_macro_f1':metrics['validation']['macro_f1']})
            write_csv(ROOT/'data_size_results.csv',summary)
    # Each subset comparison must use TF-IDF fitted on that same subset.
    for fraction in (0.1, 0.3):
        fraction_rows=[r for r in summary if r['fraction']==fraction]
        folder=ROOT/f'bert_{int(fraction*100)}pct'
        write_csv(folder/'comparison.csv',fraction_rows)
        completed=json.loads((folder/'completed.json').read_text(encoding='utf-8'))
        completed['comparison']=fraction_rows
        completed['comparison_protocol']='Same training subset for both methods'
        write_json(folder/'completed.json',completed)
        (folder/'report.txt').write_text(json.dumps(completed,ensure_ascii=False,indent=2),encoding='utf-8')
    write_json(ROOT/'completed.json',{'status':'complete','results':summary,
        'limitations':'One seed; equal epochs, not equal update budget. Fixed presets, no final-test-based model selection.'})
    print('ALL PRESET DATA-SIZE EXPERIMENTS COMPLETE',flush=True)


if __name__=='__main__':
    main()
