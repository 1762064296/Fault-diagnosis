import os
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from scipy.fft import fft
import xgboost as xgb
import optuna
from sklearn.metrics import f1_score, recall_score, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib
import json
import config


# ==========================
# 主函数
# ==========================
def main():
    # 配置路径
    train_path = r"./output/train_features.csv"     # 预处理过的训练集数据路径
    valid_path = r"./output/valid_features.csv"     # 预处理过的验证集数据路径
    output_path = r"./model"                        # 模型信息保存路径

    os.makedirs(output_path, exist_ok=True)
    # 加载数据
    train_df = pd.read_csv(train_path)
    valid_df = pd.read_csv(valid_path)

    feature_cols = [c for c in train_df.columns if c != "tag"]
    X_train, y_train_raw = train_df[feature_cols], train_df["tag"]
    X_valid, y_valid_raw = valid_df[feature_cols], valid_df["tag"]

    # 标签编码
    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_valid = le.transform(y_valid_raw)

    # 保存编码器（预测时还原标签用）
    joblib.dump(le, os.path.join(output_path, "label_encoder.pkl"))

    # --------------------------
    # Optuna 超参数搜索
    # --------------------------
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "random_state": 42,
            'tree_method': 'hist',
            'device': 'cuda',
            'objective': 'multi:softmax',
            "eval_metric": "mlogloss"
        }

        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_valid)
        macro_f1 = f1_score(y_valid, y_pred, average="macro")
        recall = recall_score(y_valid, y_pred, average="macro")

        # 记录额外信息
        trial.set_user_attr("macro_f1", macro_f1)
        trial.set_user_attr("recall", recall)

        # 优化目标：macro-F1 优先，相同 F1 时 recall 高者优先
        return macro_f1 + 1e-4 * recall

    print("开始超参数搜索...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=50)

    print("最佳参数:", study.best_params)
    print("最佳目标值:", study.best_value)
    with open(os.path.join(config.model_dir, "params.json"), "w", encoding="utf-8") as file:
        # 使用 json.dump() 将数据写入文件
        json.dump(study.best_params, file, indent=4)
    best_trial = study.best_trial
    print("调参阶段验证集最佳 Macro-F1:", best_trial.user_attrs["macro_f1"])
    print("调参阶段验证集最佳 Recall:", best_trial.user_attrs["recall"])


if __name__ == "__main__":
    main()
