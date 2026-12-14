# NLP 独立环境

环境位置：F:\NLP\.venv
基础 Python：D:\anaconda\python.exe（Python 3.11）

## PowerShell 使用

无需激活，直接使用环境内 Python 最稳妥：

```powershell
cd F:\NLP
.\.venv\Scripts\python.exe -X utf8 check_nlp_env.py
.\.venv\Scripts\python.exe -X utf8 train_tfidf.py
```

也可在 PowerShell 中激活：

```powershell
cd F:\NLP
.\.venv\Scripts\Activate.ps1
```

若本机 PowerShell 策略阻止激活，继续使用上面的完整 Python 路径即可。
CMD 中可执行 activate_nlp.bat，或 call F:\NLP\.venv\Scripts\activate.bat。
VS Code/PyCharm 的解释器请选择 F:\NLP\.venv\Scripts\python.exe。

## 安装内容

- GPU 版 PyTorch 2.9.1，CUDA 12.6 运行时（官方 cu126 源）。
- Transformers 4.x、Accelerate、Datasets、Evaluate、Safetensors。
- NumPy、SciPy、scikit-learn、joblib，与现有 TF-IDF 保存模型兼容。
- pandas、Matplotlib、Seaborn、tqdm、ipykernel。

无需单独安装系统 CUDA Toolkit；使用已安装的 NVIDIA 驱动和 PyTorch 自带运行时。
未全局注册 Jupyter 内核，在编辑器中直接选择环境即可。

## 验证范围

check_nlp_env.py 检查 CUDA、GPU 矩阵运算、随机初始化的小型 BERT 的
FP16 前向/反向传播和参数更新、Trainer 导入及现有 TF-IDF 模型加载。
结果保存在 artifacts\environment_check.json。
这不代表已下载中文 BERT 预训练权重，也不代表已开始 AFQMC 微调。

## 重建环境

```powershell
D:\anaconda\python.exe -m venv F:\NLP\.venv
F:\NLP\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
F:\NLP\.venv\Scripts\python.exe -m pip install -r F:\NLP\requirements_bert.txt
```

requirements_bert.txt 是主要依赖约束；requirements_nlp.lock.txt 记录本次
实际安装的全部版本。复现相同版本时，先安装上面的 GPU PyTorch，再安装锁定文件。

## 本机 Anaconda 运行库兼容处理

本机基础 Anaconda 自带的 MSVC 运行库为 14.27，系统运行库为 14.50。
PyTorch 初次导入出现 c10.dll WinError 1114。已在本环境的 sitecustomize.py
中预加载 System32 中的现有 MSVC 运行库，验证 CUDA 和 FP16 训练均通过。
该处理只作用于本环境，不修改系统文件和基础 Anaconda。

修复源文件保存在 env_support\sitecustomize.py。若删除后重建环境，请执行：

```powershell
Copy-Item F:\NLP\env_support\sitecustomize.py F:\NLP\.venv\Lib\site-packages\sitecustomize.py
```

PyTorch 官方安装包已通过 SHA-256 校验，暂保留在 .downloads，便于本机重建。
若使用本地 wheel 安装 PyTorch，可执行：

```powershell
F:\NLP\.venv\Scripts\python.exe -m pip install torch==2.9.1+cu126 --no-index --find-links F:\NLP\.downloads
```

实际安装的各版本及 GPU 测试结果见 artifacts\environment_check.json。
