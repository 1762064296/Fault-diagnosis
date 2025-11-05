import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from scipy.fft import fft
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
import os
import sklearn.preprocessing._label
sys.modules['sklearn.preprocessing.label'] = sklearn.preprocessing._label
from sklearn.preprocessing import LabelEncoder
import config
from sklearn.metrics import f1_score
import plotly.express as px
import plotly.graph_objects as go
import joblib
import optuna
import json
import dtreeviz

def main():
    print("开始训练模型...")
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
    le: LabelEncoder = joblib.load(os.path.join(config.model_dir, "label_encoder.pkl"))
    y_train = le.fit_transform(y_train_raw)
    y_valid = le.transform(y_valid_raw)
    with open(os.path.join(config.model_dir, "params.json"), "r", encoding="utf-8") as file:
        # 使用 json.dump() 将数据写入文件
        best_params = json.load(file)

    t0 = time.time()
    # --------------------------
    # 用最佳参数重新训练 (train+valid)
    # --------------------------
    model = xgb.XGBClassifier(**best_params)
    X_all = pd.concat([X_train, X_valid])
    y_all = np.concatenate([y_train, y_valid])
    model.fit(X_all, y_all)

    train_time = time.time() - t0
    print(f"训练完成，共耗时 {train_time:.1f} 秒")

    # ---------- 保存模型与训练摘要 ----------
    # 保存模型文件
    model_path = os.path.join(config.model_dir, "xgb_model.json")
    model.get_booster().save_model(model_path)
    print("所有结果已保存至：", config.output_dir)

    # ---------- 可视化第一棵树 ----------
    print("开始可视化第一棵树...")
    # XGBoost 的第一棵树索引 0
    tree_index = 0
    booster = model.get_booster()
    # 使用 dtreeviz 可视化
    viz = dtreeviz.model(
        model,
        X_all,
        y_all,
        target_name='tag',
        feature_names=feature_cols,
        tree_index=tree_index,
        class_names=[str(c) for c in le.classes_],
    )
    tree_viz_path = os.path.join(config.model_dir, "xgb_tree_0.svg")
    vizRender = viz.view(scale=1, fontname='SimHei')
    vizRender.save(tree_viz_path)
    print("第一棵树可视化已保存至：", tree_viz_path)

    # ---------- 特征重要性可视化 ----------
    print("开始绘制特征重要性...")
    importance = model.get_booster().get_score(importance_type='weight')
    importance_df = pd.DataFrame({
        'feature': list(importance.keys()),
        'importance': list(importance.values())
    }).sort_values(by='importance', ascending=False)

    fig = px.bar(importance_df, x='feature', y='importance', title='XGBoost Feature Importance')
    feature_imp_path = os.path.join(config.model_dir, "feature_importance.html")
    fig.write_html(feature_imp_path)
    print("特征重要性已保存至：", feature_imp_path)

if __name__ == "__main__":
    main()