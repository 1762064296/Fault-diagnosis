# predict.py
import os
import sys
import pandas as pd
import xgboost as xgb
import sklearn.preprocessing._label
sys.modules['sklearn.preprocessing.label'] = sklearn.preprocessing._label
from sklearn.preprocessing import LabelEncoder
import joblib  # 用来保存/加载 LabelEncoder
from xgboost_train import extract_features
try:
    import openpyxl  # 用于读写Excel文件
except ImportError:
    print("❌ 缺少openpyxl库，请运行: pip install openpyxl")
    sys.exit(1)

# ==========================
# 配置
# ==========================
MODEL_PATH = r"./model/xgb_model.json"       # 训练好的 XGBoost 模型
ENCODER_PATH = r"./model/label_encoder.pkl"  # 保存好的 LabelEncoder
INPUT_PATH = r"./data/test/test0926"                 # 待预测数据路径
OUTPUT_PATH = r"./output/"     # 输出预测结果我的
EXCEL_PATH = r"E:\工作\中煤航测遥感集团\地理信息分公司-软件工程部\国网比赛\中煤航测遥感集团有限公司—杨林栋—日期0926.xlsx"  # 现有Excel文件路径，由用户指定


def load_dataset(path):
    data = []
    for filename in os.listdir(path):
        if filename.endswith(".txt"):
            filepath = os.path.join(path, filename)
            features = extract_features(filepath)
            features['file_name'] = filename
            data.append(features)
    if len(data) == 0:
        print(f"❌ 目录 {INPUT_PATH} 中无.txt格式的数据")
        sys.exit(1)
    return pd.DataFrame(data)


def update_excel_with_predictions(excel_path, predictions_dict):
    """
    更新Excel文件中的类别列

    Args:
        excel_path: Excel文件路径
        predictions_dict: 预测结果字典 {文件名: 预测标签}
    """
    # 读取Excel文件
    df = pd.read_excel(excel_path)

    # 检查必要的列是否存在
    # required_cols = ['序号', '文件名称', '类别', '备注']
    # missing_cols = [col for col in required_cols if col not in df.columns]
    # if missing_cols:
    #     print(f"❌ Excel文件缺少必要的列: {missing_cols}")
    #     return False

    # 更新类别列
    updated_count = 0
    for idx, row in df.iterrows():
        filename = row['文件名称']
        if filename in predictions_dict:
            df.at[idx, '类别'] = predictions_dict[filename]
            updated_count += 1

    # 保存更新后的Excel文件
    df.to_excel(excel_path, index=False)
    print(f"✅ 已更新 {updated_count} 个文件的预测结果到Excel文件")
    return True


def main(excel_path=None):
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 模型文件 {MODEL_PATH} 不存在！")
        sys.exit(1)
    if not os.path.exists(ENCODER_PATH):
        print(f"❌ 标签编码器 {ENCODER_PATH} 不存在！")
        sys.exit(1)
    if not os.path.exists(INPUT_PATH):
        print(f"❌ 输入文件 {INPUT_PATH} 不存在！")
        sys.exit(1)

    # 1. 加载模型
    booster = xgb.Booster()
    booster.load_model(MODEL_PATH)

    # 2. 加载标签编码器
    le: LabelEncoder = joblib.load(ENCODER_PATH)

    # 3. 读取输入数据
    print("开始加载数据...")
    data = load_dataset(INPUT_PATH)
    data_train = data.drop("file_name", axis=1)

    # 转换成 DMatrix
    dtest = xgb.DMatrix(data_train)

    # 4. 预测
    preds_proba = booster.predict(dtest)
    preds = preds_proba.argmax(axis=1)
    preds_labels = le.inverse_transform(preds)  # 转换回原始标签

    # 5. 创建预测结果字典
    predictions_dict = dict(zip(data['file_name'], preds_labels))

    # 6. 保存结果
    if excel_path and os.path.exists(excel_path):
        # 更新现有Excel文件
        print(f"正在更新Excel文件: {excel_path}")
        if update_excel_with_predictions(excel_path, predictions_dict):
            print(f"✅ Excel文件更新完成: {excel_path}")
        else:
            print("❌ Excel文件更新失败")

    # 同时保存CSV格式的结果（保留原有功能）
    result_df = data.copy()
    result_df["pred_label"] = preds_labels
    # 展开概率列
    proba_cols = [f"proba_{cls}" for cls in le.classes_]
    result_df[proba_cols] = preds_proba
    result = result_df[['file_name', 'pred_label']]

    result_df.to_csv(os.path.join(OUTPUT_PATH, "predictions_0923.csv"), index=False, encoding="utf-8-sig")
    result.to_csv(os.path.join(OUTPUT_PATH, "result_0923.csv"), index=False, encoding="utf-8-sig")
    print(f"✅ CSV结果已保存到 {OUTPUT_PATH}")


if __name__ == "__main__":
    # 从命令行参数获取Excel文件路径
    excel_path = EXCEL_PATH
    if len(sys.argv) > 1:
        excel_path = sys.argv[1]
        if not os.path.exists(excel_path):
            print(f"❌ 指定的Excel文件 {excel_path} 不存在！")
            sys.exit(1)
    else:
        print("提示: 可以通过命令行参数指定Excel文件路径")
        print("用法: python predict.py <excel_file_path>")

    main(excel_path)
