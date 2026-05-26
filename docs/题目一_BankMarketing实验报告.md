# 题目一实验报告：Bank Marketing 客户响应预测

## 摘要（Problem definition and understanding）

本实验使用 UCI Bank Marketing 数据集，目标是构建一个二分类模型，在电话营销场景下预测客户是否会订购定期存款（目标列 `y`）。数据包含客户个人特征（年龄、职业、婚姻、教育等）、账户信息（余额、贷款等）、营销交互信息（联系渠道、通话时长、历史营销结果）以及若干宏观经济指标。问题具有类别不平衡、异构特征类型和潜在后验特征（如 `duration`）等挑战。

## 1. 数据分析及处理（Data analysis & processing）

### 1.1 数据概览

- 使用数据文件：`dataset/bank-additional/bank-additional-full.csv`。
- 总样本数：41188，正样本（订购）占比约 11.27%。
- 特征包括 10 个数值（例如 `age`, `duration`, `campaign`, `pdays`, `emp.var.rate`, `euribor3m`, `nr.employed` 等）和 10 个类别特征（`job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `day_of_week`, `poutcome`）。

### 1.2 数据质量与探索性分析

- 数据集中没有缺失值（按原始说明）。
- 类别分布偏斜：`y` 的负类远多于正类（约 9:1）。
- `duration` 与目标 `y` 关系强烈（通话时间越长，转化概率越高），但 `duration` 属于通话结束后才能观察到的后验信息，可能导致过乐观评估。

（注：具体分布图、相关性矩阵和类别频次可在代码运行结果目录 `docs/results` 中生成的图中查看。）

### 1.3 特征处理

- 数值特征：使用中位数填充（`SimpleImputer(strategy='median')`）随后标准化（`StandardScaler`）。
- 类别特征：使用众数填充后进行 One-Hot 编码（`OneHotEncoder(handle_unknown='ignore')`）。
- 对类别不平衡，训练阶段使用类权重或 `scale_pos_weight`（XGBoost）以提高正类召回。

## 2. 模型构建（Model construction）

使用统一的 Pipeline（`ColumnTransformer` + estimator）对比以下算法：

- 逻辑回归（`LogisticRegression`，`class_weight='balanced'`）
- 决策树（`DecisionTreeClassifier`，`class_weight='balanced'`）
- 随机森林（`RandomForestClassifier`，`class_weight='balanced_subsample'`）
- XGBoost（`XGBClassifier`，设置 `scale_pos_weight`）

超参数调优策略：对每种模型使用 `RandomizedSearchCV`（3 折分层 CV），以 `F1` 作为搜索目标，针对树模型与 XGBoost 扩大候选次数以寻找更好的配置。

训练/测试拆分：80% 训练，20% 测试，`stratify=y`，随机种子 42。

## 3. 实验结果与分析（Experimental results & analysis）

所有结果已输出到 `docs/results`（包含包含 `duration` 的主试验）以及 `docs/results_no_duration`（去除 `duration` 的稳健性试验）。主要指标见下：

### 3.1 主实验（包含 `duration`）主要指标

| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.9054 | 0.5551 | 0.8093 | **0.6585** | 0.9474 | 0.6503 |
| XGBoost | 0.8949 | 0.5201 | **0.8642** | 0.6494 | **0.9520** | **0.6816** |

分析：随机森林取得最高 F1，说明在兼顾 Precision/Recall 下表现最好；XGBoost 在排序指标（ROC-AUC/PR-AUC）上稍优。

### 3.2 去除 `duration` 后的指标（稳健性实验）

| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.8747 | 0.4583 | 0.6153 | **0.5253** | 0.8117 | 0.4930 |
| XGBoost | 0.8497 | 0.3968 | 0.6422 | 0.4905 | 0.8059 | 0.4824 |

分析：去除 `duration` 后所有模型性能下降明显，表明 `duration` 对预测贡献大，但其中包含后验信息。因此针对“营销前预测”场景，应选择不含 `duration` 的模型与评估结果。

### 3.3 特征重要性与业务解释

- 含 `duration` 时，`duration`、宏观经济指标（`nr.employed`, `euribor3m`, `cons.conf.idx`）和 `age` 为主要驱动因素。
- 去除 `duration` 后，宏观经济指标与历史营销结果（`poutcome_success`）上位，表明客户订购意愿受宏观环境与历史接触效果影响。

详细特征排序及混淆矩阵、对比图请参见 `docs/results` 和 `docs/results_no_duration` 中的 CSV 与 PNG 文件。

## 4. 结论与可能改进（Conclusion & possible improvements）

结论：

1. 在包含 `duration` 的评估下，随机森林取得最佳 F1（0.6585），但该评估可能被后验信息放大。
2. 去除 `duration` 后表现下降（最佳 F1=0.5253），更符合营销前决策场景；此时宏观指标与历史营销结果成为核心预测因子。

改进建议：

1. 引入更细致的特征工程：例如针对类别变量的 target encoding、交叉特征或时间窗口内的行为汇总。
2. 使用更严格的时间序列分割或按日期的训练/测试划分，避免信息泄露（数据按时间顺序排列）。
3. 在不平衡学习上尝试 SMOTE、ensemble with bagging/stacking 或阈值移动策略以提高 Precision-Recall 平衡。
4. 对业务端：评估召回-成本权衡，结合成本敏感学习（例如自定义损失或成本矩阵）选择最终模型。

## 附录：复现实验与主要输出文件

运行主脚本：

```bash
./src/run.sh
```

主要输出路径（含说明）：

- `docs/results/metrics_summary.csv`：测试集上各模型的主要评分。
- `docs/results/best_model_top_features.csv`：最佳模型的特征重要性表。
- `docs/results/best_model.joblib`：最佳模型序列化文件。
- `docs/results/best_model_classification_report.txt`：最佳模型分类报告。
- `docs/results/model_comparison.png`、`docs/results/top_features.png`：可视化图表。

---

报告结束。
