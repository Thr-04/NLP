# 鲁棒性测试与多随机种子实验

## 固定实验协议

- 种子预先固定为 42、2024、2025。42 复用已有完整训练，其他两个重新微调。
- 同一份训练30898、内部验证3434、最终本地测试4316样本；不重新划分。
- 每次相同预训练权重和3轮训练；batch8、累积2、学习率2e-5、长度128、FP16。
- 每个种子独立使用内部验证集选检查点及阈值。报告全部种子，不按测试效果挑种子。
- 标准差用样本标准差 ddof=1，单位为百分点，不是置信区间。
- TF-IDF 在固定划分上是确定性基线，不重复生成虚假的随机种子结果。
- 原演示系统继续使用种子42，新增实验不覆盖已有模型。

运行新增种子训练：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 run_multiseed.py
```

已完成的种子会跳过。部分训练目录失败时，不会静默覆盖；请参考 README_BERT.md
从实际存在的检查点恢复。不要在旧进程仍运行时恢复同一目录。

## 构造的探索性挑战集

artifacts\robustness\challenge_v1.jsonl：160例，8类各20例，正负各80例。
类别包括：同义改写、否定与相反操作、同主题不同意图、实体与别名、数字与条件、
非标准表达与字形、礼貌词与标点、问题顺序交换。

标签由AI构造和语义自检，尚未经过独立双人标注；本轮是探索性诊断，不能替代权威基准。
实体与数值变化采用具体案例的“目标及关键条件一致”规则，不机械标负。
例如“3期/三期”是同值表达，而“分3期每期还多少/分6期每期还多少”所求数量可能不同。
该规则可能比AFQMC的意图匹配标签严格，解释结果时需区分。

每例包含 base_sentence1、base_sentence2、base_label、变换后两句、预期label、
relation和rationale。relation有：

- label_preserving：标点、别名、同义表达等，预期标签保持。
- label_changing：操作、意图、关键目标/条件变化，预期标签改变。

不能把 label_changing 用例的预测改变算成鲁棒性失败。
joint_accuracy 要求变换前后均正确；保持相同预测也可能是两次都错。
部分基准问句对是自匹配，它们是人工设计参照，不是自然语料样本。
每类仅20例、且模板间相关，不能做强统计推广。

SHA-256和冻结时间记录在 challenge_manifest.json。冻结后不根据预测删改用例。
challenge_review.csv 的独立评审列留空，供两个评审分别标注并裁决分歧；
若复核后更改标签，请保留v1并发布v2，不能覆盖已评估版本。

## 顺序交换实验

除20例构造探针外，将原dev的全部4316对问题交换次序。
固定模型和阈值，比较判断改变率、分数绝对变化、正反向准确率。
余弦相似度本身对称，但联合编码BERT不保证对称。
总准确率变化不大，也可能有很多逐样本预测发生变化。

## 运行评估和汇总

只评估当前已完成的模型：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 evaluate_robustness.py --available
```

全部种子训练结束后：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 evaluate_robustness.py
.\.venv\Scripts\python.exe -X utf8 summarize_stability.py
```

评估固定阈值，无调参或再训练。已有评估结果按模型、阈值、用例及dev文件哈希校验缓存。

## 输出

- artifacts\multiseed\seed_2024 / seed_2025：模型、检查点、日志和原始指标。
- artifacts\multiseed\seed_results.csv：每个种子的指标与阈值。
- artifacts\multiseed\aggregate_metrics.csv：均值、样本标准差、范围。
- artifacts\multiseed\pairwise_disagreement.csv：不同种子的逐样本预测不一致率。
- artifacts\robustness\challenge_predictions_*.csv：每个用例、原始与变换后的预测。
- artifacts\robustness\category_metrics_*.csv：类别准确率与联合正确率。
- artifacts\robustness\order_predictions_*.csv：全部真实样本的正反向分数与标签。
- artifacts\robustness\probe_summary.csv / order_swap_summary.csv / relation_metrics.csv：汇总。
- artifacts\stability_analysis\robustness_stability_report.html：带4张图的独立HTML报告。

只有3个种子，本实验覆盖训练随机性的变化，不覆盖不同数据划分、硬件或所有运行时非确定性。
原数据量实验仍然只使用种子42；不要将本次多种子结果误称为覆盖所有数据量方案。
原最终测试已被查看与分析，后续针对弱点开发模型时需要新的独立评价数据。
