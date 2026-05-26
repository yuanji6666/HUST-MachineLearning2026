from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bank Marketing classification experiment")
    parser.add_argument(
        "--data",
        type=str,
        default="dataset/bank-additional/bank-additional-full.csv",
        help="Path to csv dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="docs/results",
        help="Directory to save experiment outputs.",
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Disable hyperparameter tuning and use default model configs.",
    )
    parser.add_argument(
        "--drop-duration",
        action="store_true",
        help="Drop duration feature to avoid target leakage style signal.",
    )
    return parser.parse_args()


def load_data(data_path: Path, drop_duration: bool) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(data_path, sep=";")
    if "y" not in df.columns:
        raise ValueError("Target column 'y' not found in the input dataset.")
    y = (df["y"].str.strip().str.lower() == "yes").astype(int)
    X = df.drop(columns=["y"])
    if drop_duration and "duration" in X.columns:
        X = X.drop(columns=["duration"])
    return X, y


def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    return preprocessor, numeric_cols, categorical_cols


def build_models(preprocessor: ColumnTransformer, scale_pos_weight: float) -> Dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        solver="liblinear",
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    DecisionTreeClassifier(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    XGBClassifier(
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=6,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        reg_lambda=1.0,
                        min_child_weight=1,
                        tree_method="hist",
                        n_jobs=-1,
                        scale_pos_weight=scale_pos_weight,
                    ),
                ),
            ]
        ),
    }


def get_search_spaces(scale_pos_weight: float) -> Dict[str, Dict[str, List]]:
    return {
        "logistic_regression": {
            "model__C": [0.05, 0.1, 0.3, 1.0, 3.0, 10.0],
        },
        "decision_tree": {
            "model__max_depth": [4, 6, 8, 12, None],
            "model__min_samples_split": [2, 5, 10, 20],
            "model__min_samples_leaf": [1, 2, 5, 10],
            "model__criterion": ["gini", "entropy"],
        },
        "random_forest": {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [None, 10, 14, 18],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2", None],
        },
        "xgboost": {
            "model__n_estimators": [200, 300, 500],
            "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "model__max_depth": [3, 4, 6, 8],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__min_child_weight": [1, 3, 5],
            "model__reg_lambda": [0.5, 1.0, 2.0],
            "model__scale_pos_weight": [scale_pos_weight],
        },
    }


def tune_or_fit_model(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    tune: bool,
    search_space: Dict[str, List],
) -> Tuple[Pipeline, Dict]:
    if not tune:
        pipeline.fit(X_train, y_train)
        return pipeline, {}

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    total_candidates = int(np.prod([len(v) for v in search_space.values()]))
    n_iter = min(total_candidates, 12 if name in {"random_forest", "xgboost"} else 10)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=search_space,
        n_iter=n_iter,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=0,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, {"best_params": search.best_params_, "best_cv_f1": float(search.best_score_)}


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred.astype(float)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
    }
    return metrics


def extract_feature_importance(model: Pipeline) -> pd.DataFrame:
    preprocessor: ColumnTransformer = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importance = np.abs(estimator.coef_).ravel()
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    fi_df = pd.DataFrame({"feature": feature_names, "importance": importance})
    fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
    return fi_df


def save_confusion_matrix(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    output_dir: Path,
) -> None:
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_dir / f"confusion_matrix_{model_name}.png", dpi=150)
    plt.close()


def save_model_comparison_plot(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    plot_df = metrics_df[["model", "f1", "roc_auc", "pr_auc"]].melt(id_vars="model", var_name="metric", value_name="score")
    plt.figure(figsize=(10, 5))
    sns.barplot(data=plot_df, x="model", y="score", hue="metric", palette="Set2")
    plt.ylim(0, 1)
    plt.title("Model Comparison (F1 / ROC-AUC / PR-AUC)")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close()


def save_feature_importance_plot(fi_df: pd.DataFrame, output_dir: Path, model_name: str, topk: int = 20) -> None:
    top_df = fi_df.head(topk).iloc[::-1]
    plt.figure(figsize=(9, 7))
    sns.barplot(data=top_df, x="importance", y="feature", hue="feature", palette="crest", legend=False)
    plt.title(f"Top {topk} Important Features - {model_name}")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_dir / "top_features.png", dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_data(data_path, drop_duration=args.drop_duration)
    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / max(positive_count, 1)

    models = build_models(preprocessor, scale_pos_weight)
    search_spaces = get_search_spaces(scale_pos_weight)

    all_metrics: List[Dict] = []
    model_objects: Dict[str, Pipeline] = {}
    tuning_logs: Dict[str, Dict] = {}

    for name, model in models.items():
        fitted_model, tuning_info = tune_or_fit_model(
            name=name,
            pipeline=model,
            X_train=X_train,
            y_train=y_train,
            tune=not args.no_tune,
            search_space=search_spaces[name],
        )
        metrics = evaluate_model(fitted_model, X_test, y_test)
        metrics["model"] = name
        all_metrics.append(metrics)
        model_objects[name] = fitted_model
        tuning_logs[name] = tuning_info
        save_confusion_matrix(fitted_model, X_test, y_test, name, output_dir)

    metrics_df = pd.DataFrame(all_metrics).sort_values(["f1", "roc_auc"], ascending=False).reset_index(drop=True)
    metrics_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    save_model_comparison_plot(metrics_df, output_dir)

    best_model_name = metrics_df.loc[0, "model"]
    best_model = model_objects[best_model_name]
    best_fi = extract_feature_importance(best_model)
    best_fi.to_csv(output_dir / "best_model_top_features.csv", index=False)

    if not best_fi.empty:
        save_feature_importance_plot(best_fi, output_dir, best_model_name, topk=20)

    best_model_path = output_dir / "best_model.joblib"
    joblib.dump(best_model, best_model_path)

    y_test_pred = best_model.predict(X_test)
    report_text = classification_report(y_test, y_test_pred, digits=4)
    with open(output_dir / "best_model_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    experiment_summary = {
        "data_path": str(data_path),
        "num_samples": int(X.shape[0]),
        "num_features": int(X.shape[1]),
        "target_positive_rate": float(y.mean()),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "train_size": int(X_train.shape[0]),
        "test_size": int(X_test.shape[0]),
        "best_model": best_model_name,
        "best_model_path": str(best_model_path),
        "tuning_enabled": not args.no_tune,
        "drop_duration": args.drop_duration,
        "tuning_logs": tuning_logs,
    }
    with open(output_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(experiment_summary, f, indent=2, ensure_ascii=False)

    print("Experiment completed.")
    print(f"Best model: {best_model_name}")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
