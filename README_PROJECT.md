# 项目交付与运行入口

## 1. 查看实验报告

用浏览器打开 artifacts\analysis\project_report.html。
报告自带全部图片，可复制到其他电脑查看。
图表原图、逐样本对比、错误抽样和案例解读均在 artifacts\analysis。

- aligned_predictions.csv：4316 条样本按 ID 对齐后的两个模型预测。
- error_review_50.csv：20 条 BERT 修正、15 条新增错误、15 条两者都错的随机样本。
  human_category 和 human_notes 留给人工复核；review_hint 只是规则提示。
- illustrative_cases.csv：解释性案例，包含歧义提示；不能据此推断错误类别频率。

重新生成报告：

```powershell
.\.venv\Scripts\python.exe -X utf8 analyze_results.py
```

## 2. 查看数据量实验

artifacts\experiments\data_size_results.csv 汇总 10%、30%、100% 训练数据实验。
小数据集按标签分层、种子 42，10% 是 30% 的子集；100% 复用原有结果。
每种方法在完全相同的训练子集上训练，验证与测试集合固定。
BERT 从原始预训练权重分别训练 3 轮，而不是接着完整模型训练。
固定轮数不等于固定更新步数/算力预算，本实验不能把差异完全归因于样本数量。
每个方案只运行一个随机种子，没有统计显著性结论。

复现预设实验（已完成的实验会跳过训练）：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 run_data_experiments.py
```

## 3. 本机模型对比演示

不需要额外安装 Web 框架：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 demo_app.py
```

浏览器访问 http://127.0.0.1:8501 。在终端按 Ctrl+C 停止。
也可以指定 --port 8502 更换端口。
页面同时显示两个模型的标签、各自分数/阈值和耗时。
分数含义不同，不能直接比较或当成正确概率。
默认只监听本机，输入不会上传到外部服务器。BERT 过长输入会截断并提示。
首次预测包含设备预热；演示耗时不是严格的性能基准。

若已启动后台演示，进程信息记录在 artifacts\demo_process.json，日志在
artifacts\demo_stdout.log 和 demo_stderr.log；不用重复启动同一端口。

## 4. 报告建议结构

1. 背景与问题定义：中文句子对二分类，金融问题意图匹配。
2. 数据与划分：AFQMC、去重、固定划分、标签不均衡、无标签官方 test。
3. 方法：字符 TF-IDF + 余弦阈值；BERT 联合编码 + 分类层微调。
4. 实验设置：环境、参数、种子、内部验证选模型/阈值、评价指标。
5. 结果：整体指标、混淆矩阵、训练过程、数据量实验。
6. 错误分析：修正与新增错误、具体案例、歧义与未验证解释。
7. 演示系统、结论与局限。

不要把模型分数描述成可靠正确率；不要把自动复核提示说成已完成的人工标注。
最终测试已被查看和分析。后续若反复基于这些样本开发，应另留独立评估集。

## 5. 新增：鲁棒性与多随机种子实验

完整说明：README_ROBUSTNESS.md。
最终报告：artifacts\stability_analysis\robustness_stability_report.html。

- 固定种子42、2024、2025，训练/验证/测试划分与超参数一致。
- 完整数据BERT平均准确率72.77%，样本标准差0.22个百分点。
- 平均Macro-F1为69.64%，样本标准差0.41个百分点（ddof=1；不是置信区间）。
- 160例、8类探索性挑战集已冻结并评估；标签未经独立双人复核，不当作权威基准。
- 4316对真实问题的顺序交换测试：三个BERT种子的判断改变率约10.40%–11.86%。
- 原部署模型仍是种子42，没有根据最终测试结果选择并替换种子。
- 所有汇总指标均已从逐样本预测重新计算验证。

重新汇总和检查：

```powershell
.\.venv\Scripts\python.exe -X utf8 summarize_stability.py
.\.venv\Scripts\python.exe -X utf8 validate_new_experiments.py
```
