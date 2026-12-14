# 中文 BERT 问题匹配微调

本项目在 google-bert/bert-base-chinese 上进行句子对二分类微调。
使用已保存的 TF-IDF split_manifest.csv，不重新划分数据。

## 数据和方法

- 训练 30898 对、内部验证 3434 对、最终本地测试 4316 对（官方 dev）。
- train.json 与 dev.json 的文件 SHA-256、划分清单 SHA-256 保存在 run_config.json。
- 联合编码问题 A、问题 B；最大合计长度 128 token；动态补齐到 8 的倍数。
- 训练 3 轮；batch size 8；梯度累积 2（有效批大小 16）。
- 学习率 2e-5；AdamW；weight decay 0.01；线性调度、10% warmup；FP16。
- 每轮按内部验证集 Macro-F1（阈值 0.5）保存检查点，最终恢复最佳检查点。
- 最佳模型恢复后，只用内部验证集搜索最终阈值，然后在官方 dev 上做一次最终评估。
- 无标签的官方 test 只生成预测文件，不计算准确率。

## 环境与启动

```powershell
.\.venv\Scripts\python.exe -u -X utf8 train_bert.py
```

预训练模型从本地 models\bert-base-chinese 加载，不在线执行远程代码。
首次权重由 ModelScope 下载，model.safetensors SHA-256 为：
3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3
该哈希与 google-bert/bert-base-chinese 的镜像元数据一致。
下载清单见 models\bert-base-chinese\download_manifest.json。

现有输出目录非空时脚本拒绝覆盖。开展新实验须指定新目录：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 train_bert.py --output-dir artifacts\bert_run2
```

不要为了重新训练直接复用已有输出，也不要通过重复看最终测试结果选参数。

## 训练进度

- artifacts\bert_train.log：本次训练控制台日志。
- artifacts\bert\progress.json：最新进度，包含 step、epoch、验证指标、预计剩余时间。
- artifacts\bert\progress.jsonl：完整进度记录。
- artifacts\bert\checkpoints：每轮检查点，最多保留两个；含优化器状态以支持恢复。

训练失败或中断时，选择实际存在的最近检查点恢复，示例：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 train_bert.py --resume-from-checkpoint artifacts\bert\checkpoints\checkpoint-1932
```

检查点编号以实际文件夹为准；没有任何检查点时应另开输出目录重新训练。
只在原训练进程已停止后恢复，避免两个进程写同一目录。

## 训练完成后的输出

- best_model：最佳模型、分词器和 decision_threshold.json。
- metrics.json：验证指标、最终本地测试指标和固定 0.5 阈值下的测试指标。
- comparison.csv：TF-IDF 与微调 BERT 的指标对比。
- dev_predictions.csv / dev_errors.csv：全部最终预测与错误案例。
- validation_predictions.csv / threshold_search.csv：验证预测与选阈值记录。
- test_predictions.csv / test_predictions.jsonl：无标签官方 test 的预测。
- completed.json / report.txt：仅全部训练及预测完成后写入。

最佳检查点选择使用阈值 0.5 的 Macro-F1；阈值搜索在恢复最佳检查点后进行。
TF-IDF 和 BERT 的指标均来自相同的官方 dev 样本，且最终阈值均只使用内部验证集。
匹配分数并非经过校准的正确概率。

## 单对问题预测

待训练结束后运行：

```powershell
.\.venv\Scripts\python.exe -X utf8 predict_bert.py --sentence1 "银行卡预留手机号怎么修改" --sentence2 "如何更换银行卡绑定的手机号"
```

## 训练检查

小样本测试使用完整预训练 BERT，训练两步并验证损失有限，不查看最终测试集：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 train_bert.py --smoke-test --output-dir artifacts\bert_smoke_new
```

小样本测试结果不代表正式训练效果，也不保存为正式模型。
