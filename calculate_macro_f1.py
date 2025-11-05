# calculate_macro_f1.py - 计算Excel中类别和预测类别的宏F1分数
import pandas as pd
import sys
from sklearn.metrics import f1_score, classification_report, confusion_matrix, accuracy_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')

def calculate_macro_f1_from_excel_file(excel_path, label, pred_label):
    """从Excel文件计算宏F1分数"""
    try:
        print(f"正在读取Excel文件: {excel_path}")
        df = pd.read_excel(excel_path)

        print(f"Excel文件包含 {len(df)} 行数据")
        print(f"Excel文件列名: {list(df.columns)}")

        # # 检查必要的列
        # if label not in df.columns:
        #     print(f"错误: Excel文件缺少{label}列")
        #     return None
        #
        # if '预测类别' not in df.columns:
        #     print(f"错误: Excel文件缺少{pred_label}列")
        #     return None

        # 获取有效的行
        print("\n数据预处理...")
        original_len = len(df)

        # 过滤有效数据
        valid_mask = (
            df[label].notna() &
            df[pred_label].notna() &
            (df[label] != '') &
            (df[pred_label] != '') &
            (df[label] != 'nan') &
            (df[pred_label] != 'nan')
        )

        valid_df = df[valid_mask]
        valid_len = len(valid_df)

        print(f"原始样本数: {original_len}")
        print(f"有效样本数: {valid_len}")
        print(f"过滤掉的样本数: {original_len - valid_len}")

        if valid_len == 0:
            print("错误: 没有找到有效的类别和预测类别数据")
            return None

        # 转换为字符串确保一致性
        true_labels = valid_df[label].astype(str)
        pred_labels = valid_df[pred_label].astype(str)

        # 去除字符串两端空格
        true_labels = true_labels.str.strip()
        pred_labels = pred_labels.str.strip()

        # 获取所有类别
        unique_true = set(true_labels)
        unique_pred = set(pred_labels)
        all_labels = sorted(unique_true.union(unique_pred))

        print(f"\n类别统计:")
        print(f"真实类别数: {len(unique_true)}")
        print(f"预测类别数: {len(unique_pred)}")
        print(f"所有类别: {all_labels}")

        # 检查类别分布
        print(f"\n真实类别分布:")
        true_counts = true_labels.value_counts().sort_index()
        for label, count in true_counts.items():
            print(f"  {label}: {count}")

        print(f"\n预测类别分布:")
        pred_counts = pred_labels.value_counts().sort_index()
        for label, count in pred_counts.items():
            print(f"  {label}: {count}")

        # 计算各种指标
        print("\n" + "="*60)
        print("评估结果")
        print("="*60)

        # 准确率
        accuracy = accuracy_score(true_labels, pred_labels)
        print(f"准确率: {accuracy:.6f}")

        # 宏精确率
        macro_precision_score = precision_score(true_labels, pred_labels, average='macro')
        print(f"宏精确率: {macro_precision_score:.6f}")

        # 宏召回率
        macro_recall_score = recall_score(true_labels, pred_labels, average='macro')
        print(f"宏召回率: {macro_recall_score:.6f}")

        # 宏F1分数
        macro_f1 = f1_score(true_labels, pred_labels, average='macro')
        print(f"宏F1分数: {macro_f1:.6f}")

        # 微F1分数（等于准确率）
        micro_f1 = f1_score(true_labels, pred_labels, average='micro')
        print(f"微F1分数: {micro_f1:.6f}")

        # 加权F1分数
        weighted_f1 = f1_score(true_labels, pred_labels, average='weighted')
        print(f"加权F1分数: {weighted_f1:.6f}")

        # 每个类别的F1分数
        try:
            individual_f1 = f1_score(true_labels, pred_labels, average=None, labels=all_labels)
            print("\n各类别F1分数:")
            for label, f1 in zip(all_labels, individual_f1):
                count_true = (true_labels == label).sum()
                count_pred = (pred_labels == label).sum()
                print(f"  {label}: {f1:.6f} (真实:{count_true}, 预测:{count_pred})")
        except Exception as e:
            print(f"计算各类别F1分数时出错: {e}")

        # 混淆矩阵
        try:
            print(f"\n混淆矩阵:")
            cm = confusion_matrix(true_labels, pred_labels, labels=all_labels)

            # 打印列标题
            header = "真实\\预测" + "".join([f"{label:>10}" for label in all_labels])
            print(header)

            # 打印每一行
            for i, true_label in enumerate(all_labels):
                row_values = [f"{cm[i][j]:>10}" for j in range(len(all_labels))]
                row_str = f"{true_label:>8} " + "".join(row_values)
                print(row_str)

        except Exception as e:
            print(f"生成混淆矩阵时出错: {e}")

        # 详细分类报告
        try:
            print(f"\n详细分类报告:")
            report = classification_report(true_labels, pred_labels, labels=all_labels, digits=4, zero_division=0)
            print(report)
        except Exception as e:
            print(f"生成分类报告时出错: {e}")

        # 保存结果到文件
        result_summary = {
            'accuracy': float(accuracy),
            'macro_f1': float(macro_f1),
            'micro_f1': float(micro_f1),
            'weighted_f1': float(weighted_f1),
            'valid_samples': int(valid_len),
            'total_samples': int(original_len),
            'unique_true_labels': len(unique_true),
            'unique_pred_labels': len(unique_pred)
        }

        import json
        with open("macro_f1_results.json", "w", encoding="utf-8") as f:
            json.dump(result_summary, f, indent=2, ensure_ascii=False)

        print(f"\n评估结果已保存到: macro_f1_results.json")
        return macro_f1

    except Exception as e:
        print(f"处理Excel文件时出错: {e}")
        return None

def main():
    # if len(sys.argv) < 2:
    #     print("使用方法: python calculate_macro_f1.py <excel_file_path>")
    #     print("示例: python calculate_macro_f1.py results.xlsx")
    #     sys.exit(1)
    #
    # excel_path = sys.argv[1]
    excel_path = r'E:\工作\中煤航测遥感集团\地理信息分公司-软件工程部\国网比赛\中煤航测遥感集团有限公司—参赛选手姓名—20250923.xlsx'
    label = '类别'
    pred_label = '预测类别0926'

    try:
        macro_f1 = calculate_macro_f1_from_excel_file(excel_path, label, pred_label)

        if macro_f1 is not None:
            print(f"\n{'='*60}")
            print(f"最终结果: 宏F1分数 = {macro_f1:.6f}")
            print(f"{'='*60}")

            # 根据分数给出建议
            if macro_f1 >= 0.998:
                print("优秀！已达到竞赛要求的99.8%+目标！")
            elif macro_f1 >= 0.99:
                print("很好！接近竞赛目标，可以进一步优化。")
            elif macro_f1 >= 0.95:
                print("良好，但需要进一步改进以达到竞赛要求。")
            else:
                print("需要显著改进模型性能。")
        else:
            print("计算宏F1分数失败")
            sys.exit(1)

    except FileNotFoundError:
        print(f"错误: 找不到文件 {excel_path}")
        sys.exit(1)
    except Exception as e:
        print(f"运行时出错: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()