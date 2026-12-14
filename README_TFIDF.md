# AFQMC：字符 TF-IDF + 余弦相似度

本目录的两个脚本只依赖本地 AFQMC 数据，无需 GPU、分词工具或在线模型。
“训练”包含两步：在训练文本上拟合 TF-IDF 词表和 IDF；在验证集上选择分类阈值。
不使用神经网络或梯度下降，也不是调用大模型 API。

## 1. 文件位置

将代码放在项目根目录，保持已有数据结构：

```text
NLP\
  train_tfidf.py
  predict_tfidf.py
  requirements_tfidf.txt
  README_TFIDF.md
  afqmc_public\
    train.json
    dev.json
    test.json
```

数据是 JSON Lines：每行一个对象，不是整个文件一个 JSON 数组。
`train.json`、`dev.json` 必须有 sentence1、sentence2、label（0 或 1）；
`test.json` 可无标签，缺少此文件时跳过官方测试预测。
输入采用 UTF-8，支持 BOM。只去除文本首尾空白，保留否定、数字等信息。

## 2. 安装依赖

在 PowerShell 或 Anaconda Prompt 中执行：

```powershell
python -m pip install -r requirements_tfidf.txt
```

依赖版本在 Python 3.11.7 上验证。如果当前环境已经能导入这些包，可直接运行。

## 3. 训练与评估

```powershell
python -X utf8 train_tfidf.py
```

默认路径以脚本所在目录为基准，不依赖终端当前目录。
也可以指定数据和输出路径：

```powershell
python -X utf8 train_tfidf.py --data-dir afqmc_public --output-dir artifacts\tfidf
```

完整步骤：

1. 校验数据；训练集内将 A/B 与 B/A 视为相同问题对。
2. 合并同标签重复训练对；丢弃训练集内标签冲突的整组问题对。
3. 依据问题文本排除与官方 dev 重叠的训练对，不查看 dev 标签作训练决策；dev 原样保留。
4. 将清理后的官方 train 按标签比例分为 90% 拟合训练集与 10% 内部验证集，随机种子 42。
5. 仅在拟合训练集的两个问题字段上学习字符 TF-IDF；每个问题出现一次计一个文档。
6. 默认字符 1–2 gram、min_df=2、sublinear_tf=True、L2 归一化，最多 100000 个特征。
7. 对每对问题计算对应稀疏向量的点积，即余弦相似度；不会创建 N×N 相似度矩阵。
8. 在内部验证集搜索 0 至 1、间隔 0.005 的 201 个阈值，以 Macro-F1 最大为目标。
9. 得分 >= 阈值判为 1，否则为 0；Macro-F1 相同时依次按准确率、更接近 0.5、更高阈值决胜。
10. 固定模型和阈值，在官方 dev 上做本地最终评估；不重新拟合词表。
11. 用同一模型预测无标签的官方 test，仅输出预测，不虚构测试准确率。

这是本地评估协议，不能直接当作官方排行榜成绩。不要反复根据 dev 结果调参；
如比较超参数，应使用内部验证集选择方案，最后再评估 dev。
“匹配分数”是字符 TF-IDF 余弦相似度，不是经过校准的概率。
空词表/全未登录字符会得到零向量，相关余弦分数按 0 处理。

## 4. 输出

默认生成 `artifacts\tfidf\`，同一路径再次训练会覆盖已有同名结果，保留实验时请使用新输出目录。

| 文件 | 内容 |
|---|---|
| model.joblib | TF-IDF 向量器、阈值、训练配置与版本 |
| metrics.json | 验证与最终评估指标、混淆矩阵、清理统计、全预测为 0 的参照指标 |
| report.txt | 易读指标摘要 |
| run_config.json | 参数、依赖版本、特征数 |
| threshold_search.csv | 各阈值的验证集表现 |
| split_manifest.csv | 各源文件样本 ID 与固定划分；无原始 ID 时使用从 0 开始的原文件行号 |
| validation_predictions.csv | 内部验证集分数与预测 |
| dev_predictions.csv | 本地最终评估的全部预测 |
| dev_errors.csv | 官方 dev 中预测错误的样本 |
| test_predictions.csv | 官方 test 预测，真实标签留空 |
| test_predictions.jsonl | id、字符串 label 的逐行预测格式 |

CSV 使用 UTF-8 BOM，可用 Excel 查看。混淆矩阵顺序为 `[[TN, FP], [FN, TP]]`。
标签 1 是匹配类；Macro-F1 是标签 0 与 1 的 F1 的算术平均。

## 5. 输入两个问题预测

```powershell
python -X utf8 predict_tfidf.py --sentence1 "银行卡预留手机号怎么修改" --sentence2 "如何更换银行卡绑定的手机号"
```

指定其他实验的模型：

```powershell
python -X utf8 predict_tfidf.py --model artifacts\tfidf\model.joblib --sentence1 "如何开通自动还款" --sentence2 "如何关闭自动还款"
```

该基线可能把开通/关闭等高度重合但不同意图的问题判错，这正是之后与 BERT 对比的重点。
只加载自己生成或可信来源的 joblib 文件。

## 6. 批量预测

输入文件格式与 AFQMC 相同，可带标签，也可不带标签：

```powershell
python -X utf8 predict_tfidf.py --input afqmc_public\test.json --output artifacts\tfidf\batch_predictions.csv
```

## 7. 参数实验

例如字符 1–3 gram，保存到独立目录：

```powershell
python -X utf8 train_tfidf.py --ngram-min 1 --ngram-max 3 --output-dir artifacts\tfidf_1_3
```

其他参数：`--validation-size`、`--seed`、`--min-df`、`--max-features`。
使用 `python train_tfidf.py --help` 查看全部选项。
