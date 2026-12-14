"""Run preset BERT seeds 2024/2025; reuse seed 42 without changing splits."""
import json
from pathlib import Path
import subprocess
import sys

BASE=Path(__file__).resolve().parent
ROOT=BASE/'artifacts/multiseed'


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    protocol={'seeds':[42,2024,2025],'split_manifest':'artifacts/tfidf/split_manifest.csv',
              'reuse_seed_42':'artifacts/bert','epochs':3,'batch_size':8,'gradient_accumulation':2,
              'learning_rate':2e-5,'max_length':128,'seed_selection':'fixed before new runs; all runs reported',
              'checkpoint_selection':'internal validation Macro-F1 at threshold 0.5',
              'threshold_selection':'internal validation Macro-F1; step 0.005',
              'std':'sample standard deviation, ddof=1','deployment':'keep seed 42; no best-test-seed selection'}
    (ROOT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    for seed in [2024,2025]:
        folder=ROOT/f'seed_{seed}'
        if (folder/'completed.json').exists():
            print(f'Reusing completed seed {seed}',flush=True)
            continue
        command=[sys.executable,'-u','-X','utf8',str(BASE/'train_bert.py'),'--seed',str(seed),'--output-dir',str(folder)]
        print(f'START SEED {seed}',flush=True)
        with (ROOT/f'seed_{seed}.log').open('w',encoding='utf-8') as stream:
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            for line in process.stdout:
                stream.write(line);stream.flush()
                if 'PROGRESS' in line or 'COMPLETE' in line or 'Error' in line:
                    print(f'[seed {seed}] '+line.rstrip(),flush=True)
            if process.wait():
                raise RuntimeError(f'Seed {seed} failed. See its log; resume explicitly from a saved checkpoint if needed.')
        print(f'FINISHED SEED {seed}',flush=True)
    (ROOT/'training_completed.json').write_text(json.dumps({'status':'complete','seeds':[42,2024,2025]}),encoding='utf-8')
    print('ALL PRESET SEED TRAINING COMPLETE',flush=True)


if __name__=='__main__':main()
