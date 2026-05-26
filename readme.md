# HUST-MaichineLearning 2026Spring

# 课题选择：题目一 Bank Marketing 客户响应预测

项目目录说明

- `dataset/`：原始数据文件，包含多个 Bank Marketing 的 CSV 版本；主实验使用 `dataset/bank-additional/bank-additional-full.csv`。
- `src/`：所有实验代码和运行脚本。
	- `bank_marketing_experiment.py`：主实验脚本（数据读取、预处理、模型训练/调参、评估、导出结果）。
	- `run.sh`：一键运行主实验并将结果写入 `docs/results`。
	- `README.md`：`src` 下的使用说明。
- `docs/`：实验文档与结果。
	- `题目一_BankMarketing实验报告.md`：本次作业的实验报告（方法、结果与结论）。
	- `results/`：主实验（包含 `duration`）的输出目录，包含模型与可视化文件。
	- `results_no_duration/`：稳健性实验（去除 `duration`）的输出目录。

主要结果文件说明（位于 `docs/results/` 和 `docs/results_no_duration/`）

- `metrics_summary.csv`：各模型在测试集上的主要指标表（accuracy、precision、recall、f1、roc_auc、pr_auc）。
- `best_model_top_features.csv`：最佳模型（基于 F1）计算的特征重要性（按重要性排序）。
- `best_model.joblib`：保存的最佳模型对象（可用 `joblib.load` 加载）。
- `best_model_classification_report.txt`：最佳模型的分类报告（precision/recall/f1/detail）。
- `model_comparison.png`：可视化的模型指标对比图（F1 / ROC-AUC / PR-AUC）。
- `top_features.png`：最佳模型前 N 个重要特征条形图。
- `confusion_matrix_<model>.png`：每个候选模型的混淆矩阵图像（例如 `confusion_matrix_random_forest.png`）。
- `experiment_summary.json`：实验配置与汇总信息（数据路径、样本数、特征列表、调参结果、最佳模型名称等）。

如何复现实验

1. 激活虚拟环境（项目根目录下的 `.venv`）：

```bash
source .venv/bin/activate
```

2. 一键运行主实验（含调参）：

```bash
./src/run.sh
```

3. 若要运行去除 `duration` 的稳健性实验：

```bash
.venv/bin/python src/bank_marketing_experiment.py \
	--data dataset/bank-additional/bank-additional-full.csv \
	--output-dir docs/results_no_duration \
	--drop-duration
```

备注：在 macOS 上若使用 `xgboost` 遇到库加载问题，请确保已安装 `libomp`（`brew install libomp`）。

更多细节请参见 `docs/题目一_BankMarketing实验报告.md`。
