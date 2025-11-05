import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from scipy.fft import fft
import os
import config

def extract_features(file_path):
    """
    从时间序列数据中提取特征。
    """
    data = np.loadtxt(file_path)

    # 1. 时域特征
    time_features = {
        'mean': np.mean(data),                  # 信号均值：反映信号整体偏移量，判断是否存在直流分量或负载不均
        'std': np.std(data),                    # 标准差：反映信号波动幅度，值越大说明振动越剧烈
        'rms': np.sqrt(np.mean(data ** 2)),     # 均方根 (Root Mean Square)：信号能量或有效值，常用于衡量设备振动能量
        'peak_to_peak': np.ptp(data),           # 峰峰值：信号最大值与最小值之差，敏感于突发冲击或脉冲性故障
        'skewness': skew(data),                 # 偏度：信号分布的不对称性，正值表示偏右，负值表示偏左，可反映波形畸变
        'kurtosis': kurtosis(data)              # 峭度：信号分布的尖峭程度，值大表示含有尖锐脉冲，对轴承、齿轮故障敏感
    }

    # 2. 频域特征 (通过傅里叶变换)
    fft_vals = np.abs(fft(data))
    fft_freq = np.fft.fftfreq(len(data))

    # 只取正频率部分
    half_len = len(fft_vals) // 2
    fft_vals = fft_vals[:half_len]
    fft_freq = fft_freq[:half_len]

    # 找到主频及其幅值
    max_freq_idx = np.argmax(fft_vals)
    freq_features = {
        'main_freq': fft_freq[max_freq_idx],            # 主频：幅值最大的频率分量，对应设备的转速频率或故障特征频率
        'main_freq_amplitude': fft_vals[max_freq_idx],  # 主频幅值：主频处的振动强度，幅值越大表示该频率特征越明显
        'freq_variance': np.var(fft_vals),              # 频谱方差：频域能量分布的离散程度，大说明能量集中在少数频率点，小说明分布较均匀
    }

    # 合并所有特征
    return {**time_features, **freq_features}


def load_dataset(path):
    data = []
    for filename in os.listdir(path):
        if filename.endswith(".txt"):
            filepath = os.path.join(path, filename)
            name_features = filename.split("_")         # 提取 tag
            features = extract_features(filepath)
            features["tag"] = name_features[0]
            data.append(features)
    return pd.DataFrame(data)


def ensure_dir(d):
    os.makedirs(d, exist_ok=True)


def save_csv(df, path):
    df.to_csv(path, index=False, encoding='utf-8-sig')


def main():
    ensure_dir(config.output_dir)

    print("加载训练/测试数据...")
    # 训练集 & 测试集
    train_df = load_dataset(config.train_dataset)
    test_df = load_dataset(config.test_dataset)

    # 保存原始特征
    save_csv(train_df, os.path.join(config.output_dir, "train_features.csv"))
    save_csv(test_df, os.path.join(config.output_dir, "valid_features.csv"))


if __name__ == "__main__":
    main()