"""Audit all three seeds and publish the robustness/stability report."""
import base64
import csv
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
ROOT=BASE/'artifacts/multiseed'
ROB=BASE/'artifacts/robustness'
OUT=BASE/'artifacts/stability_analysis'
PATHS={42:BASE/'artifacts/bert',2024:ROOT/'seed_2024',2025:ROOT/'seed_2025'}
METRICS=['accuracy','precision_match','recall_match','f1_match','macro_f1']
ZH={'accuracy':'准确率','precision_match':'匹配类精确率','recall_match':'匹配类召回率','f1_match':'匹配类F1','macro_f1':'Macro-F1'}


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def fig(name):
    plt.tight_layout();plt.savefig(OUT/name,dpi=150,bbox_inches='tight');plt.close()


def embed(name,caption):
    data=base64.b64encode((OUT/name).read_bytes()).decode()
    return f'<figure><img alt="{html.escape(caption)}" src="data:image/png;base64,{data}"><figcaption>{html.escape(caption)}</figcaption></figure>'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert read(ROB/'evaluation_status.json')['complete']
    reference=read(BASE/'artifacts/bert/run_config.json')
    manifest_hash=hashlib.sha256((BASE/'artifacts/tfidf/split_manifest.csv').read_bytes()).hexdigest()
    assert manifest_hash==reference['manifest_sha256']
    with (BASE/'artifacts/tfidf/split_manifest.csv').open(encoding='utf-8-sig',newline='') as stream:
        expected_train=[r['id'] for r in csv.DictReader(stream) if r['split']=='train']
    rows=[];predictions={};audit=[]
    for seed,path in PATHS.items():
        assert (path/'completed.json').exists(),seed
        config=read(path/'run_config.json');metrics=read(path/'metrics.json')
        assert config['arguments']['seed']==seed
        for key in ['epochs','batch_size','gradient_accumulation','max_length','learning_rate']:
            assert config['arguments'][key]==reference['arguments'][key],(seed,key)
        assert config['arguments'].get('train_fraction',1.0)==1.0
        assert config['split_counts']==reference['split_counts']
        assert config['manifest_sha256']==manifest_hash
        assert config['data_sha256']==reference['data_sha256']
        if seed!=42:
            with (path/'training_subset.csv').open(encoding='utf-8-sig',newline='') as stream:
                actual=[r['id'] for r in csv.DictReader(stream)]
            assert actual==expected_train
        logs=[json.loads(line) for line in (path/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
        assert abs(max(r['eval_macro_f1'] for r in logs if 'eval_macro_f1' in r)-metrics['best_validation_macro_f1_at_0_5'])<1e-10
        row={'seed':seed,'threshold':metrics['threshold'],'best_checkpoint':metrics['best_checkpoint'],
             'validation_macro_f1':metrics['validation']['macro_f1'],**{k:metrics['local_test_official_dev'][k] for k in METRICS}}
        rows.append(row)
        frame=pd.read_csv(path/'dev_predictions.csv',dtype={'id':str})
        assert frame.id.is_unique and len(frame)==4316
        predictions[seed]=frame.set_index('id')
        audit.append({'seed':seed,'same_hyperparameters':True,'same_data_and_manifest_hashes':True,
                      'training_rows':30898,'checkpoint_selection_verified':True})
    for seed in [2024,2025]:
        a=predictions[42];b=predictions[seed].loc[a.index]
        assert (a[['sentence1','sentence2','true_label']]==b[['sentence1','sentence2','true_label']]).all().all()
    per_seed=pd.DataFrame(rows)
    per_seed.to_csv(ROOT/'seed_results.csv',index=False,encoding='utf-8-sig')
    aggregate=pd.DataFrame([{'metric':key,'mean':per_seed[key].mean(),'sample_std':per_seed[key].std(ddof=1),
                             'min':per_seed[key].min(),'max':per_seed[key].max(),'n_seeds':3} for key in METRICS])
    aggregate.to_csv(ROOT/'aggregate_metrics.csv',index=False,encoding='utf-8-sig')
    baseline=read(BASE/'artifacts/tfidf/metrics.json')['local_test_official_dev']
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig0,axes=plt.subplots(1,2,figsize=(10,4.3))
    for ax,key in zip(axes,['accuracy','macro_f1']):
        values=per_seed[key].to_numpy()*100
        bars=ax.bar([str(s) for s in per_seed.seed],values,color=['#197d92','#5a91ae','#87acbf'])
        ax.bar_label(bars,fmt='%.2f',padding=3)
        ax.axhline(baseline[key]*100,color='#9d6b54',linestyle='--',label='TF-IDF 确定性基线')
        ax.set(title=ZH[key],ylabel='百分比（%）',xlabel='训练随机种子',ylim=(0,100));ax.legend(fontsize=9)
    fig('01_seed_comparison.png')
    model_names=['tfidf','bert_seed42','bert_seed2024','bert_seed2025']
    robust={name:read(ROB/f'results_{name}.json') for name in model_names}
    suite=read(ROB/'challenge_manifest.json')
    for result in robust.values():assert result['signature']['suite_sha256']==suite['sha256']
    categories=[r['category'] for r in robust['tfidf']['categories']]
    matrix=np.array([[next(r['accuracy'] for r in robust[name]['categories'] if r['category']==cat)*100 for cat in categories] for name in model_names])
    fig0,ax=plt.subplots(figsize=(13,4.3));im=ax.imshow(matrix,cmap='YlGnBu',vmin=0,vmax=100,aspect='auto')
    for (i,j),value in np.ndenumerate(matrix):ax.text(j,i,f'{value:.0f}',ha='center',va='center',color='white' if value>=75 else '#173145')
    ax.set(xticks=range(8),xticklabels=categories,yticks=range(4),yticklabels=['TF-IDF','BERT 42','BERT 2024','BERT 2025'],title='探索性挑战集：分类型准确率（每类20例）')
    plt.setp(ax.get_xticklabels(),rotation=20,ha='right');fig0.colorbar(im,ax=ax,label='准确率（%）');fig('02_probe_categories.png')
    swap_rows=[]
    for name in model_names:
        order=robust[name]['order_swap']
        detail=pd.read_csv(ROB/f'order_predictions_{name}.csv')
        corrected=int(((detail.forward_label!=detail.label)&(detail.swapped_label==detail.label)).sum())
        regressed=int(((detail.forward_label==detail.label)&(detail.swapped_label!=detail.label)).sum())
        assert corrected+regressed==order['label_flips']
        swap_rows.append({'model':name,**{k:order[k] for k in ['n','label_flips','label_flip_rate','mean_absolute_score_change','max_absolute_score_change']},
            'wrong_to_correct':corrected,'correct_to_wrong':regressed,
            'forward_accuracy':order['forward_metrics']['accuracy'],'swapped_accuracy':order['swapped_metrics']['accuracy']})
    swap=pd.DataFrame(swap_rows);swap.to_csv(ROB/'order_swap_summary.csv',index=False,encoding='utf-8-sig')
    order42=pd.read_csv(ROB/'order_predictions_bert_seed42.csv',dtype={'id':str})
    changed=order42[order42.label_changed==1].copy()
    changed['absolute_score_change']=(changed.forward_score-changed.swapped_score).abs()
    changed=changed.merge(predictions[42][['sentence1','sentence2']].reset_index(),on='id',validate='one_to_one')
    examples=changed.sort_values('absolute_score_change',ascending=False).head(10)
    examples.to_csv(ROB/'order_flip_examples.csv',index=False,encoding='utf-8-sig')
    if len(changed):
        review=changed.sample(n=min(50,len(changed)),random_state=42).copy()
        review['review_notes']=''
        review.to_csv(ROB/'order_flip_review_50.csv',index=False,encoding='utf-8-sig')
    fig0,ax=plt.subplots(figsize=(9,4.2));bars=ax.bar(['TF-IDF','BERT 42','BERT 2024','BERT 2025'],swap.label_flip_rate*100,color=['#8999ad','#197d92','#5a91ae','#87acbf'])
    ax.bar_label(bars,labels=[f'{r.label_flip_rate*100:.2f}%\n({r.label_flips}例)' for r in swap.itertuples()],padding=5)
    ax.set(ylabel='判断改变比例（%）',title='4,316 对真实问题：交换顺序后的判断变化',ylim=(0,max(15,float(swap.label_flip_rate.max()*100)+5)));fig('03_order_sensitivity.png')
    disagreement=np.zeros((3,3))
    seeds=[42,2024,2025]
    for i,left in enumerate(seeds):
        for j,right in enumerate(seeds):
            a=predictions[left];b=predictions[right].loc[a.index]
            disagreement[i,j]=np.mean(a.pred_label.to_numpy()!=b.pred_label.to_numpy())
    pd.DataFrame(disagreement,index=seeds,columns=seeds).to_csv(ROOT/'pairwise_disagreement.csv',encoding='utf-8-sig')
    fig0,ax=plt.subplots(figsize=(5.5,4.3));ax.imshow(disagreement*100,cmap='Blues',vmin=0,vmax=max(20,float(disagreement.max()*100)))
    for (i,j),value in np.ndenumerate(disagreement):ax.text(j,i,f'{value*100:.2f}%',ha='center',va='center')
    ax.set(xticks=range(3),xticklabels=seeds,yticks=range(3),yticklabels=seeds,title='不同训练种子的逐样本预测不一致率',xlabel='种子',ylabel='种子');fig('04_seed_disagreement.png')
    overall=pd.DataFrame([{'model':name,**robust[name]['probe_metrics'],'joint_accuracy':robust[name]['probe_joint_accuracy']} for name in model_names])
    overall.to_csv(ROB/'probe_summary.csv',index=False,encoding='utf-8-sig')
    probe_aggregate=pd.DataFrame([{'metric':key,'mean':overall.loc[overall.model!='tfidf',key].mean(),
                                   'sample_std':overall.loc[overall.model!='tfidf',key].std(ddof=1),'n_seeds':3}
                                  for key in ['accuracy','macro_f1','joint_accuracy']])
    probe_aggregate.to_csv(ROB/'probe_aggregate.csv',index=False,encoding='utf-8-sig')
    category_aggregate=pd.DataFrame([{'category':cat,'n_cases':20,'mean_accuracy':float(matrix[1:,i].mean()/100),
                                       'sample_std':float(matrix[1:,i].std(ddof=1)/100),'n_seeds':3}
                                      for i,cat in enumerate(categories)])
    category_aggregate.to_csv(ROB/'category_aggregate.csv',index=False,encoding='utf-8-sig')
    weakest=category_aggregate.sort_values('mean_accuracy').iloc[0]
    preserve=[]
    for name in model_names:
        frame=pd.read_csv(ROB/f'challenge_predictions_{name}.csv')
        for relation in ['label_preserving','label_changing']:
            part=frame[frame.relation==relation]
            preserve.append({'model':name,'relation':relation,'n':len(part),'base_accuracy':part.base_correct.mean(),
                             'variant_accuracy':part.correct.mean(),'joint_accuracy':part.joint_correct.mean(),
                             'prediction_change_rate':part.prediction_changed.mean()})
    pd.DataFrame(preserve).to_csv(ROB/'relation_metrics.csv',index=False,encoding='utf-8-sig')
    label_guide='''<p class="warning">本挑战集由 AI 构造并做结构与语义自检，标签尚未经过独立双人标注。160例均分为8类，正负各80；每类只有20例，单个样本就影响该类5个百分点。实体和数字类采用“目标与关键条件一致”的明确规则，可能比 AFQMC 的意图匹配标准更严格。结果只用于诊断，不能当成新的权威基准或推广到真实总体。</p>'''
    display=per_seed[['seed','threshold']+METRICS].copy()
    for k in METRICS:display[k]=display[k].map(lambda v:f'{v*100:.2f}%')
    display=display.rename(columns=ZH)
    agg_display=pd.DataFrame([{'指标':ZH[r.metric],'均值 ± 样本标准差':f'{r.mean*100:.2f}% ± {r.sample_std*100:.2f} 个百分点',
                               '范围':f'{r.min*100:.2f}% – {r.max*100:.2f}%'} for r in aggregate.itertuples()])
    probe_display=overall[['model','accuracy','macro_f1','joint_accuracy']].copy()
    for col in ['accuracy','macro_f1','joint_accuracy']:probe_display[col]=probe_display[col].map(lambda v:f'{v*100:.2f}%')
    swap_display=swap.copy()
    for col in ['label_flip_rate','forward_accuracy','swapped_accuracy']:swap_display[col]=swap_display[col].map(lambda v:f'{v*100:.2f}%')
    overlap=read(ROB/'overlap_audit.json')
    body=f'''<h1>鲁棒性与随机种子稳定性实验</h1><p class="lead">AFQMC · 固定划分 · 预设种子 42 / 2024 / 2025 · 完整报告</p>
    <h2>实验设计与审计</h2><p>复用种子42的完整训练结果，新增2024、2025两次从相同预训练模型开始的微调。训练/验证/测试样本、数据文件哈希、划分清单哈希及超参数已核对一致。每次训练3轮，batch 8、累积2、学习率2e-5、最大长度128、FP16。随机初始化的分类层、训练顺序和 Dropout 随种子变化。</p>
    <p>每个种子独立按内部验证集 Macro-F1（阈值0.5）选检查点，再在内部验证集选择最终阈值。全部预设种子均报告，不按最终测试成绩挑种子；演示系统仍使用原来的种子42模型。TF-IDF 是固定数据上的确定性基线，不伪造三次随机训练结果。</p>
    <h2>多随机种子结果</h2>{display.to_html(index=False)}{agg_display.to_html(index=False)}
    <p>标准差使用 ddof=1，单位为百分点；它不是置信区间。只有3个种子，不能据此声称统计显著或稳定性已被充分证明。固定数据划分只测量训练随机性的变化，未覆盖重新划分数据带来的不确定性。</p>
    {embed('01_seed_comparison.png','三次完整训练与固定TF-IDF基线')}{embed('04_seed_disagreement.png','总体指标接近也可能在具体样本上判断不同')}
    <h2>160例探索性挑战集</h2>{label_guide}
    <p>测试集在预测前冻结，SHA-256：<code>{suite['sha256']}</code>。没有用挑战集选阈值、调参数或选择最佳种子。与官方 train 的完全相同问题对重叠 {overlap['exact_pair_overlap_official_train']} 条，与官方 dev 重叠 {overlap['exact_pair_overlap_official_dev']} 条；这不等于排除了语义相近样本或预训练语料重叠。</p>
    <p>测试包含同义改写、否定与相反操作、同主题不同意图、实体与别名、数字与条件、非标准表达与字形、礼貌词与标点、问题顺序交换。数字等值表达与实体别名可为正例；目标或数量变化是否为负例取决于该例所求答案，不机械翻转标签。</p>
    {probe_display.to_html(index=False)}<p>joint_accuracy 要求基准问句对和变换后问句对均判对。许多基准是相同句子的自匹配，属于人工设计的参照；不能把它与随机自然语料直接比较。全套用例存在模板相关性，不能按160个独立随机样本解释。</p>
    {embed('02_probe_categories.png','类别准确率只在该20例和暂定标签下成立')}
    <p>在本套件的三次模型评估中，平均准确率最低的类别是“{weakest['category']}”，均值为{weakest['mean_accuracy']*100:.2f}%。这只定位当前20例中的弱点，不证明模型在整个类别上的真实准确率。类别均值及样本标准差另存 category_aggregate.csv。</p>
    <h2>真实测试集的顺序敏感性</h2><p>将原4,316对问题全部交换顺序，保持标签、阈值和模型不变。语义匹配预期对称；TF-IDF余弦本身对称，BERT联合编码不保证顺序不变。总体准确率变化很小也可能掩盖许多逐样本翻转。</p>
    {swap_display.to_html(index=False)}{embed('03_order_sensitivity.png','顺序交换是标签应保持的变换；没有据此重新训练模型')}
    <h3>种子42：分数变化较大的翻转案例</h3><p>下表按分数变化幅度选择10例，仅用于解释现象，不代表随机样本。另保存50条随机翻转案例供复核。</p>{examples.to_html(index=False)}
    <h2>可复现材料与后续工作</h2><p>artifacts/multiseed 保存每个种子的检查点、完整日志、seed_results.csv、aggregate_metrics.csv 和 pairwise_disagreement.csv。artifacts/robustness 保存冻结用例、哈希、逐例预测、分类型指标、顺序交换预测和关系指标。</p>
    <p>challenge_review.csv 中 reviewer_1_label、reviewer_2_label、adjudicated_label 均留空，供独立复核；现有标签状态明确为暂定。若复核导致标签改变，应发布新版本并保留本版，不覆盖已评估套件。</p>
    <p>后续可预先设计顺序交换增强或双向分数平均的实验，但本轮不基于这些结果修改模型。原最终测试集已被分析，后续改进应另留独立评估数据。现有数据量实验仍只有种子42，多种子结论仅针对完整数据的BERT。</p>'''
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>鲁棒性与稳定性实验报告</title><style>body{font:15px/1.9 "Microsoft YaHei",sans-serif;max-width:1180px;margin:40px auto;padding:0 24px;background:#f6f9fb;color:#20364a}h1{font-size:32px}h2{margin-top:38px;border-bottom:2px solid #d7e5ec;padding-bottom:8px}.lead{color:#628090}.warning{background:#fff1db;padding:18px;border-radius:10px}table{border-collapse:collapse;width:100%;background:white;font-size:12px;overflow-wrap:anywhere}td,th{border:1px solid #d9e3ea;padding:9px;text-align:left}th{background:#e9f1f5}figure{margin:24px 0;background:white;padding:12px;border-radius:10px}img{width:100%;height:auto}figcaption{font-size:12px;color:#6b8190}code{overflow-wrap:anywhere}</style><body>'''+body+'</body></html>'
    (OUT/'robustness_stability_report.html').write_text(document,encoding='utf-8')
    summary={'status':'complete','seeds':[42,2024,2025],'audit':audit,'aggregate_metrics':aggregate.to_dict('records'),
             'robustness_suite_sha256':suite['sha256'],'n_probes':160,'label_status':'provisional, independent human review pending',
             'order_swap_cases_per_model':4316,'deployment_seed_unchanged':42}
    (OUT/'completed.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(aggregate.to_string(index=False),flush=True)
    print('REPORT COMPLETE:',OUT/'robustness_stability_report.html',flush=True)


if __name__=='__main__':main()
