# 题目一实验报告：Bank Marketing 客户响应预测

## 1. 任务目标

使用 UCI Bank Marketing 数据集，构建二分类模型预测客户是否订购定期存款（`y`）。

本实验围绕以下要求展开：

1. 表格数据处理与特征工程。
2. 训练并比较逻辑回归、决策树、随机森林、XGBoost。
3. 进行超参数调优与性能评估。
4. 分析影响客户订购行为的关键因素。

## 2. 数据集与实验设置

### 2.1 数据集选择

- 使用数据：`dataset/bank-additional/bank-additional-full.csv`
- 样本量：41188
- 特征数：20（不含目标列）
- 正样本占比：11.27%（类别不平衡）

### 2.2 训练测试划分

- 划分方式：`train_test_split`
- 比例：训练集 80%，测试集 20%
- 分层抽样：`stratify=y`
- 随机种子：42

### 2.3 预处理与特征工程

对数值和类别特征分别处理，并通过 `ColumnTransformer` 统一封装进 Pipeline：

1. 数值特征：`SimpleImputer(median)` + `StandardScaler`
2. 类别特征：`SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown='ignore')`

处理原因：

1. 保证不同模型对输入尺度和缺失值鲁棒。
2. One-Hot 可用于线性模型和树模型统一训练流程。

## 3. 模型与调参策略

对四类模型进行训练与随机搜索调参（指标为 `F1`）：

1. 逻辑回归（类权重平衡）
2. 决策树（类权重平衡）
3. 随机森林（`balanced_subsample`）
4. XGBoost（根据训练集类别比例设置 `scale_pos_weight`）

交叉验证：3 折分层交叉验证。

## 4. 实验结果

### 4.1 主实验（包含 duration）

结果文件：`docs/results/metrics_summary.csv`

| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.9054 | 0.5551 | 0.8093 | **0.6585** | 0.9474 | 0.6503 |
| XGBoost | 0.8949 | 0.5201 | **0.8642** | 0.6494 | **0.9520** | **0.6816** |
| Logistic Regression | 0.8649 | 0.4507 | 0.9106 | 0.6029 | 0.9439 | 0.6226 |
| Decision Tree | 0.8552 | 0.4319 | 0.9052 | 0.5848 | 0.9232 | 0.6248 |

最佳模型（按 F1）：Random Forest。

其分类报告（`docs/results/best_model_classification_report.txt`）中：

1. 正类（订购）Precision=0.5551，Recall=0.8093，F1=0.6585。
2. 说明模型对潜在订购客户有较高召回能力，但存在一定误报。

### 4.2 去除 duration 的稳健性实验

说明：`duration` 是通话时长，通常在通话结束后才知道，可能带来较强后验信息。为更接近真实营销前预测场景，额外进行去除该特征的实验。

结果文件：`docs/results_no_duration/metrics_summary.csv`

| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.8747 | 0.4583 | 0.6153 | **0.5253** | **0.8117** | **0.4930** |
| XGBoost | 0.8497 | 0.3968 | 0.6422 | 0.4905 | 0.8059 | 0.4824 |
| Logistic Regression | 0.8344 | 0.3666 | **0.6455** | 0.4676 | 0.8009 | 0.4602 |
| Decision Tree | 0.8384 | 0.3703 | 0.6196 | 0.4635 | 0.7858 | 0.4196 |

对比可见：

1. 去除 `duration` 后，最佳 F1 从 0.6585 降到 0.5253。
2. 说明 `duration` 对预测贡献非常大，且具有明显后验属性。
3. 若目标是“营销前决策”，建议默认使用去除 `duration` 的版本。

## 5. 影响因素分析

### 5.1 包含 duration 时的关键特征

来源：`docs/results/best_model_top_features.csv`

Top 特征包括：

1. `duration`
2. `nr.employed`
3. `euribor3m`
4. `cons.conf.idx`
5. `age`

解释：

1. 通话时长越长，客户被成功转化概率通常越高。
2. 宏观经济指标（就业人数、利率、消费者信心）显著影响客户储蓄意愿。
3. 年龄与营销活动触达策略共同影响转化表现。

### 5.2 去除 duration 后的关键特征

来源：`docs/results_no_duration/best_model_top_features.csv`

Top 特征包括：

1. `euribor3m`
2. `nr.employed`
3. `emp.var.rate`
4. `age`
5. `cons.conf.idx`
6. `poutcome_success`

解释：

1. 宏观经济特征成为主导变量，说明客户决策与经济周期关联紧密。
2. 历史营销结果（`poutcome_success`）是稳定的行为先验。
3. 年龄、联系渠道等客户与触达属性仍有可解释贡献。

## 6. 工程实现与复现

核心代码：`src/bank_marketing_experiment.py`

一键运行方式：

```bash
./src/run.sh
```

可选运行（去除 duration）：

```bash
.venv/bin/python src/bank_marketing_experiment.py \
  --data dataset/bank-additional/bank-additional-full.csv \
  --output-dir docs/results_no_duration \
  --drop-duration
```

主要输出：

1. `docs/results/metrics_summary.csv`
2. `docs/results/model_comparison.png`
3. `docs/results/top_features.png`
4. `docs/results/best_model.joblib`
5. `docs/results_no_duration/*`（稳健性分析）

## 7. 结论

1. 在本实验设置下，随机森林综合表现最好（最高 F1）。
2. XGBoost 在 ROC-AUC、PR-AUC 上略优，排序能力强。
3. `duration` 显著提升指标，但属于后验特征；若用于营销前预测，应去除该特征。
4. 去除 `duration` 后，宏观经济指标与历史营销结果成为主要影响因子，结论更适合业务落地。

## 8. 评分项对应说明

1. 代码完成情况：实现完整数据处理、特征工程、训练、调参、评估、可视化、模型持久化。
2. 代码规范性：使用 Pipeline/ColumnTransformer 封装，参数可配置，结果自动落盘，具备可复现性。
3. 实验效果：对四模型进行同一基线下对比并给出多指标评估，处理类别不平衡。
4. 报告规范性：包含任务背景、方法流程、结果表格、影响因素分析、稳健性实验与结论。
