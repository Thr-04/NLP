# 实验结果

这些文件记录当前版本的实验结果。表格指标采用 `0–1` 小数，完整运行输出由项目脚本写入 `artifacts/`。

| 分析 | 指标文件 | 图表 |
| --- | --- | --- |
| 同一测试集上的模型对比 | [模型指标](comparison.csv) | [模型对比](figures/model_comparison.png)、[训练曲线](figures/training_curves.png)、[混淆矩阵](figures/confusion_matrices.png) |
| 两个模型的错误重合 | [逐样本对比计数](error_summary.json) | [正确与错误组合](figures/error_overlap.png) |
| 10%、30%、100% 训练数据对比 | [数据量实验](data_size_results.csv) | [数据量曲线](figures/data_size.png) |
| 三个 BERT 随机种子 | [各次结果](seed_results.csv)、[均值和标准差](aggregate_metrics.csv)、[逐样本不一致率](pairwise_disagreement.csv) | [种子对比](figures/seed_comparison.png)、[判断不一致率](figures/seed_disagreement.png) |
| 鲁棒性测试 | [构造用例汇总](probe_summary.csv)、[按类别统计](category_aggregate.csv)、[真实问题顺序交换](order_swap_summary.csv) | [挑战集分类型准确率](figures/probe_categories.png)、[顺序敏感性](figures/order_sensitivity.png) |

正式测试结果基于 AFQMC 官方 `dev.json` 的 4,316 对问题。多种子表中的 `sample_std` 是样本标准差，换算为百分点时乘以 100。三个种子使用固定划分和相同训练参数。构造挑战集的标签由 AI 拟定，待独立人工复核。复现实验所用输入见[文件校验值](input_checksums.sha256)。
