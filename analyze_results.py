"""Rebuild figures, aligned error review, and a self-contained HTML report."""
import base64
from collections import Counter
import csv
import html
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

BASE=Path(__file__).resolve().parent
OUT=BASE/'artifacts/analysis'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'figure.dpi':140,
                     'axes.spines.top':False,'axes.spines.right':False})


def load_csv(path):
    return pd.read_csv(path,dtype={'id':str},keep_default_na=False)


def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT/name,bbox_inches='tight')
    plt.close()


def embed(name,caption):
    data=base64.b64encode((OUT/name).read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'


def main():
    tf=load_csv(BASE/'artifacts/tfidf/dev_predictions.csv')
    be=load_csv(BASE/'artifacts/bert/dev_predictions.csv')
    assert tf['id'].is_unique and be['id'].is_unique
    merged=tf.merge(be,on='id',suffixes=('_tfidf','_bert'),validate='one_to_one')
    assert len(merged)==len(tf)==len(be)==4316
    for col in ['sentence1','sentence2','true_label']:
        assert (merged[col+'_tfidf']==merged[col+'_bert']).all()
    merged=merged.rename(columns={'sentence1_tfidf':'sentence1','sentence2_tfidf':'sentence2','true_label_tfidf':'true_label'})
    merged=merged.drop(columns=['sentence1_bert','sentence2_bert','true_label_bert'])
    tc=merged.pred_label_tfidf==merged.true_label
    bc=merged.pred_label_bert==merged.true_label
    merged['group']=np.select([tc&bc,~tc&bc,tc&~bc],['两者都对','BERT修正TF-IDF','BERT新增错误'],default='两者都错')
    merged.to_csv(OUT/'aligned_predictions.csv',index=False,encoding='utf-8-sig')
    groups=merged.group.value_counts().reindex(['两者都对','BERT修正TF-IDF','BERT新增错误','两者都错']).astype(int)
    summary={'n_test':len(merged),'outcomes':groups.to_dict(),'net_additional_correct':int((~tc&bc).sum()-(tc&~bc).sum())}
    (OUT/'error_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    # Heuristics only suggest review directions; they are not verified error causes.
    def flags(row):
        a,b=row.sentence1,row.sentence2
        hints=[]
        if re.findall(r'\d+',a)!=re.findall(r'\d+',b): hints.append('数字表达不同，待复核')
        if any((word in a)!=(word in b) for word in ['不','没','无法','不能','关闭','开通']): hints.append('否定/操作词差异，待复核')
        if any((word in a)!=(word in b) for word in ['花呗','借呗','网商贷','银行卡']): hints.append('产品实体差异，待复核')
        if not hints: hints.append('需人工阅读语义与标签')
        return '；'.join(hints)
    samples=pd.concat([merged[merged.group==name].sample(n=count,random_state=42) for name,count in
                       [('BERT修正TF-IDF',20),('BERT新增错误',15),('两者都错',15)]],ignore_index=True)
    samples['review_hint']=samples.apply(flags,axis=1)
    samples['human_category']=''
    samples['human_notes']=''
    samples.to_csv(OUT/'error_review_50.csv',index=False,encoding='utf-8-sig')

    comparison=pd.read_csv(BASE/'artifacts/bert/comparison.csv')
    labels=['准确率','匹配类精确率','匹配类召回率','匹配类F1','Macro-F1']
    cols=['accuracy','precision_match','recall_match','f1_match','macro_f1']
    x=np.arange(len(cols)); fig,ax=plt.subplots(figsize=(10,4.7))
    for i,color in enumerate(['#7a8ca5','#197d92']):
        vals=comparison.iloc[i][cols].astype(float).to_numpy()*100
        bars=ax.bar(x+(i-.5)*.36,vals,.36,label=['TF-IDF','BERT'][i],color=color)
        ax.bar_label(bars,fmt='%.1f',fontsize=9,padding=3)
    ax.set(xticks=x,xticklabels=labels,ylabel='百分比（%）',ylim=(0,100),title='同一最终测试集上的模型对比（4,316 对问题）')
    ax.legend();savefig('01_model_comparison.png')
    logs=[json.loads(line) for line in (BASE/'artifacts/bert/progress.jsonl').read_text(encoding='utf-8').splitlines()]
    loss=[r for r in logs if 'loss' in r]; val=[r for r in logs if 'eval_macro_f1' in r]
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    axes[0].plot([r['step'] for r in loss],[r['loss'] for r in loss],color='#197d92')
    axes[0].set(title='BERT 训练损失',xlabel='参数更新步数',ylabel='交叉熵损失')
    for col,label in [('eval_accuracy','准确率'),('eval_macro_f1','Macro-F1')]:
        axes[1].plot([r['epoch'] for r in val],[r[col]*100 for r in val],marker='o',label=label)
    axes[1].set(title='每轮内部验证结果（阈值固定为 0.5）',xlabel='训练轮数',ylabel='百分比（%）',xticks=[1,2,3]);axes[1].legend()
    savefig('02_training_curves.png')
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,name,column in zip(axes,['TF-IDF','BERT'],['pred_label_tfidf','pred_label_bert']):
        matrix=confusion_matrix(merged.true_label,merged[column],labels=[0,1])
        ax.imshow(matrix,cmap='Blues',vmin=0,vmax=3000)
        for (i,j),value in np.ndenumerate(matrix): ax.text(j,i,str(value),ha='center',va='center',color='white' if value>1500 else '#152238',fontsize=14)
        ax.set(title=name,xticks=[0,1],xticklabels=['不匹配','匹配'],yticks=[0,1],yticklabels=['不匹配','匹配'],xlabel='预测标签',ylabel='真实标签')
    savefig('03_confusion_matrices.png')
    fig,ax=plt.subplots(figsize=(9,4.2));bars=ax.bar(groups.index,groups.values,color=['#7a8ca5','#197d92','#d58250','#a05050'])
    ax.bar_label(bars,padding=3);ax.set(title='逐样本对齐：BERT 改善与退步同时存在',ylabel='样本数',ylim=(0,2400));savefig('04_error_overlap.png')

    rows=comparison.copy(); rows['model']=['TF-IDF + 余弦相似度','微调 BERT']
    for col in cols: rows[col]=rows[col].map(lambda v:f'{v*100:.2f}%')
    rows=rows.rename(columns=dict(zip(cols,labels))).rename(columns={'model':'模型'})
    cases=[]
    notes={'5':'不同表达描述支付选项不可用，BERT 按标签判断正确。',
           '19':'逾期后何时恢复使用的同义表达，BERT 按标签判断正确。',
           '20':'包含错别字与口语化表达，BERT 按标签判断正确。',
           '114':'一个问额度，一个问产品是否相同；BERT 错误合并了意图。',
           '29':'“如何使用”与“满足什么条件才能用”可能不同，需结合标注规范复核。',
           '26':'两句均涉及找不到花呗，但原标签为不匹配；存在歧义，需人工复核。',
           '48':'“有风险吗”与“安全吗”按标签相似，但两个模型均漏判。',
           '59':'“刷脸/耍脸”的非标准表达可能增加难度，仍需进一步验证。',
           '66':'到账表达中有异常字符，可能影响匹配，属于待验证解释。'}
    for identity,note in notes.items():
        row=merged[merged.id==identity].iloc[0]
        cases.append({'ID':identity,'问题A':row.sentence1,'问题B':row.sentence2,'标签':row.true_label,
                      'TF-IDF':row.pred_label_tfidf,'BERT':row.pred_label_bert,'解读':note})
    case_table=pd.DataFrame(cases)
    case_table.to_csv(OUT/'illustrative_cases.csv',index=False,encoding='utf-8-sig')
    experimental=''
    experiment_file=BASE/'artifacts/experiments/data_size_results.csv'
    if experiment_file.exists():
        data=pd.read_csv(experiment_file)
        if len(data)==6:
            fig,axes=plt.subplots(1,2,figsize=(10,4.2))
            for name,color in [('tfidf','#7a8ca5'),('bert','#197d92')]:
                subset=data[data.model==name].sort_values('fraction')
                for ax,metric,title in zip(axes,['accuracy','macro_f1'],['准确率','Macro-F1']):
                    ax.plot(subset.fraction*100,subset[metric]*100,marker='o',color=color,label=name.upper())
                    ax.set(xlabel='训练数据比例（%）',ylabel='百分比（%）',title=title,xticks=[10,30,100]);ax.legend()
            savefig('05_data_size.png')
            display=data[['model','fraction','n_train','accuracy','macro_f1']].copy()
            for col in ['fraction','accuracy','macro_f1']: display[col]=display[col].map(lambda v:f'{v*100:.2f}%')
            experimental='<h2>训练数据量实验</h2><p>固定 10%、30%、100% 三个方案；训练子集按标签分层且嵌套。验证/测试不变。BERT 均从同一预训练权重开始，训练 3 轮，因此更新步数和实际算力预算不同。仅运行种子 42，不能据此声称统计显著或严格单调。</p>'+embed('05_data_size.png','单次运行的数据规模实验')+display.to_html(index=False)
    majority=(merged.true_label==0).mean()
    body=f'''<h1>中文问题语义匹配：实验结果与错误分析</h1>
    <p class="lead">AFQMC · 固定数据划分 · TF-IDF 与 BERT 对比</p>
    <div class="cards"><div>最终测试样本<strong>{len(merged):,}</strong></div><div>BERT 准确率<strong>{comparison.iloc[1].accuracy*100:.2f}%</strong></div><div>BERT Macro-F1<strong>{comparison.iloc[1].macro_f1*100:.2f}%</strong></div><div>净增加正确样本<strong>{summary['net_additional_correct']}</strong></div></div>
    <h2>实验协议</h2><p>官方 train 去重后固定为训练 30,898 条、内部验证 3,434 条；官方 dev 的 4,316 条作为本地最终测试。TF-IDF 仅在训练文本拟合词表和 IDF；BERT 在同一训练划分微调 3 轮。BERT 按内部验证集阈值 0.5 的 Macro-F1 选检查点，两种方法都只在内部验证集选择最终阈值。最终阈值分别为 0.295、0.350。官方 test 无标签，只生成预测，不报告准确率。</p>
    <h2>总体结果</h2>{rows.to_html(index=False)}
    <p>BERT 准确率提升 {(comparison.iloc[1].accuracy-comparison.iloc[0].accuracy)*100:.2f} 个百分点，Macro-F1 提升 {(comparison.iloc[1].macro_f1-comparison.iloc[0].macro_f1)*100:.2f} 个百分点。全部预测为不匹配时准确率约为 {majority*100:.2f}%，因此必须结合匹配类指标与 Macro-F1 评价。BERT 的匹配类精确率仍约 54.53%，误匹配仍然明显。</p>
    {embed('01_model_comparison.png','两种方法在相同样本上的比较')}
    <h2>训练过程与混淆矩阵</h2>{embed('02_training_curves.png','训练损失与内部验证集指标；不把训练损失等同于泛化能力')}{embed('03_confusion_matrices.png','行是真实标签，列是预测标签；最终验证集所选阈值')}
    <h2>逐样本错误对比</h2><p>两者都对 {groups['两者都对']} 条；BERT 修正 TF-IDF {groups['BERT修正TF-IDF']} 条；BERT 新增错误 {groups['BERT新增错误']} 条；两者都错 {groups['两者都错']} 条。改善与退步同时存在，不能只展示成功示例。</p>{embed('04_error_overlap.png','相对原始数据标签统计')}
    <h2>案例解读</h2><p>0 为不匹配，1 为匹配。以下为解释性案例，不是随机抽样或类别发生率估计。可疑标签只作复核提示，不修改最终评价标签；可能的原因属于人工解释，尚未经过消融验证。</p>{case_table.to_html(index=False)}
    <p>另提供 error_review_50.csv：按“BERT 修正/新增错误/两者都错”分层随机抽取 20/15/15 条，种子 42。人工类别与备注留空；自动提示不是已经完成的人工标注。</p>
    {experimental}
    <h2>结论与局限</h2><p>在本次固定划分和单次运行中，BERT 提高了匹配任务的整体指标，但仍可能混淆同主题的不同意图、漏掉口语或错别字表达。AFQMC 主要覆盖金融场景，不能直接推断到校园等领域。部分案例存在标注歧义；未完成独立的全量标签复核。</p>
    <p>本地最终测试结果已经被查看和分析，后续不得反复据此选参数后仍宣称它是未接触过的独立测试；如继续模型开发，应保留新的独立评估数据。预测分数不是经过校准的正确概率。</p>
    <h2>复现入口</h2><p>运行 analyze_results.py 重建本报告；run_data_experiments.py 执行预设数据规模实验；train_bert.py 和 train_tfidf.py 为训练入口。数据、版本与划分哈希见各训练目录 run_config.json。</p>'''
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>中文问题语义匹配实验报告</title><style>body{font:16px/1.8 "Microsoft YaHei",sans-serif;color:#233446;max-width:1120px;margin:48px auto;padding:0 24px;background:#f7f9fb}h1{font-size:32px;color:#123448}h2{margin-top:44px;border-bottom:2px solid #dae5eb;padding-bottom:8px}.lead{color:#66798b}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:28px 0}.cards>div{background:white;border:1px solid #dae5eb;padding:18px;border-radius:10px}.cards strong{display:block;font-size:28px;color:#197d92}table{border-collapse:collapse;width:100%;font-size:13px;background:white;overflow-wrap:anywhere}th,td{padding:10px;border:1px solid #dbe3eb;text-align:left}th{background:#eaf1f5}figure{margin:24px 0;background:white;padding:12px;border-radius:10px}img{width:100%;height:auto}figcaption{color:#66798b;font-size:13px} @media(max-width:700px){.cards{grid-template-columns:1fr 1fr}table{font-size:11px}body{padding:12px;margin:12px auto}}</style><body>'''+body+'</body></html>'
    (OUT/'project_report.html').write_text(document,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))
    print('Report:',OUT/'project_report.html')


if __name__=='__main__': main()
