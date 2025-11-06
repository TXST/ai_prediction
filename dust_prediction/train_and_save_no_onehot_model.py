#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练并保存无独热编码版本的模型
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

import pandas as pd
import numpy as np
import pickle
import json
from corrected_mixed_sites_trend_prediction import CorrectedMixedSitesTrendPrediction
from dust_solution import DustPredictor
import warnings
warnings.filterwarnings('ignore')

def create_features_without_onehot(df):
    """不包含独热编码的特征创建函数"""
    print("为所有站点创建混合特征（无独热编码）...")
    
    # 数据预处理
    predictor = DustPredictor()
    all_sites_data = []
    
    # 处理所有站点
    sites = df['站点名称'].unique()
    print(f"发现站点: {sites}")
    
    for site in sites:
        site_data = df[df['站点名称'] == site].copy()
        if len(site_data) < 10:  # 跳过数据太少的站点
            print(f"跳过站点 {site} (数据量: {len(site_data)})")
            continue
            
        site_data = predictor.robust_data_preprocessing(site_data, site)
        site_data['站点名称'] = site  # 保留站点信息
        all_sites_data.append(site_data)
        print(f"站点 {site}: {len(site_data)} 条数据")
    
    # 合并所有站点数据
    combined_data = pd.concat(all_sites_data, ignore_index=True)
    
    # 按时间排序
    if '数据时间' in combined_data.columns:
        combined_data['数据时间'] = pd.to_datetime(combined_data['数据时间'])
        combined_data = combined_data.sort_values('数据时间').reset_index(drop=True)
        print(f"合并后总数据量: {len(combined_data)}")
    
    # 创建特征
    df_features = combined_data.copy()
    print(f"原始数据形状: {df_features.shape}")
    
    # 1. 时间特征
    if '数据时间' in df_features.columns:
        df_features['小时'] = df_features['数据时间'].dt.hour
        df_features['星期'] = df_features['数据时间'].dt.dayofweek
        df_features['月份'] = df_features['数据时间'].dt.month
        df_features['是否工作日'] = (df_features['星期'] < 5).astype(int)
        
        # 周期性特征
        df_features['小时_sin'] = np.sin(2 * np.pi * df_features['小时'] / 24)
        df_features['小时_cos'] = np.cos(2 * np.pi * df_features['小时'] / 24)
        df_features['星期_sin'] = np.sin(2 * np.pi * df_features['星期'] / 7)
        df_features['星期_cos'] = np.cos(2 * np.pi * df_features['星期'] / 7)
        df_features['月份_sin'] = np.sin(2 * np.pi * df_features['月份'] / 12)
        df_features['月份_cos'] = np.cos(2 * np.pi * df_features['月份'] / 12)
    
    # 注意：这里跳过了独热编码部分！
    # # 2. 站点特征（独热编码）- 已注释掉
    print(f"添加时间特征后（无独热编码）: {df_features.shape}")
    
    # 3-6. 其余特征创建逻辑与原版相同
    target_columns = ['PM2.5（ug/m3）', 'PM10（ug/m3）', 'TSP（ug/m3）']
    
    # 3. 目标变量的特征 - 严格使用历史数据
    for target in target_columns:
        if target in df_features.columns:
            values = df_features[target]
            
            # 当前时刻的值
            df_features[f'{target}_current'] = values
            
            # 历史滞后特征
            for lag in [1, 2, 3, 5]:
                df_features[f'{target}_lag_{lag}'] = values.shift(lag)
            
            # 移动平均（基于历史数据）
            for window in [2, 3, 5, 7]:
                df_features[f'{target}_ma_{window}'] = values.rolling(window, min_periods=1).mean().shift(1)
            
            # 变化率（基于历史数据）
            for lag in [1, 2, 3]:
                df_features[f'{target}_pct_change_{lag}'] = values.pct_change(lag).shift(1)
            
            # 趋势特征（基于历史数据）
            for window in [3, 5, 7]:
                df_features[f'{target}_trend_{window}'] = values.rolling(window, min_periods=3).apply(
                    lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) >= 3 else 0, raw=False
                ).shift(1)
            
            # 波动性特征（基于历史数据）
            for window in [3, 5]:
                df_features[f'{target}_std_{window}'] = values.rolling(window, min_periods=1).std().shift(1)
                df_features[f'{target}_var_{window}'] = values.rolling(window, min_periods=1).var().shift(1)
            
            # 相对位置特征（基于历史数据）
            for window in [5, 10]:
                df_features[f'{target}_rank_{window}'] = values.rolling(window, min_periods=1).rank(pct=True).shift(1)
    
    print(f"添加目标变量特征后: {df_features.shape}")
    
    # 4. 气象特征
    weather_cols = ['温度（℃）', '湿度（%RH）', '风速（ m/s）']
    for col in weather_cols:
        if col in df_features.columns:
            values = df_features[col]
            
            # 当前时刻的值
            df_features[f'{col}_current'] = values
            
            # 历史特征
            for lag in [1, 2, 3]:
                df_features[f'{col}_lag_{lag}'] = values.shift(lag)
            
            # 移动平均
            for window in [2, 3, 5]:
                df_features[f'{col}_ma_{window}'] = values.rolling(window, min_periods=1).mean().shift(1)
            
            # 变化率
            for lag in [1, 2]:
                df_features[f'{col}_pct_change_{lag}'] = values.pct_change(lag).shift(1)
    print(f"添加气象特征后: {df_features.shape}")
    
    # 5. 交叉特征（基于历史数据）
    for i, target1 in enumerate(target_columns):
        for j, target2 in enumerate(target_columns):
            if i < j and target1 in df_features.columns and target2 in df_features.columns:
                df_features[f'{target1}_{target2}_ratio'] = (df_features[target1] / (df_features[target2] + 1e-6)).shift(1)
                df_features[f'{target1}_{target2}_diff'] = (df_features[target1] - df_features[target2]).shift(1)
    print(f"添加交叉特征后: {df_features.shape}")
    
    # 6. 站点间交互特征
    for target in target_columns:
        if target in df_features.columns:
            # 计算每个站点该指标的平均值（基于历史数据）
            site_means = df_features.groupby('站点名称')[target].expanding().mean().shift(1)
            df_features[f'{target}_site_mean'] = site_means.values
            
            # 计算每个站点该指标的标准差（基于历史数据）
            site_stds = df_features.groupby('站点名称')[target].expanding().std().shift(1)
            df_features[f'{target}_site_std'] = site_stds.values
    print(f"添加站点间交互特征后: {df_features.shape}")
    
    # 创建趋势标签（使用与原版相同的方法）
    trend_labels = {}
    threshold = 0.03  # 与原版保持一致
    for target in target_columns:
        if target in df_features.columns:
            # 使用与原版相同的create_trend_labels逻辑
            values = df_features[target]
            pct_change = values.pct_change().shift(-1)  # 下一时刻相对于当前时刻的变化率
            target_trend_labels = np.zeros(len(pct_change))
            target_trend_labels[pct_change > threshold] = 1  # 下一时刻上升
            target_trend_labels[pct_change <= threshold] = 0  # 下一时刻下降
            trend_labels[target] = target_trend_labels[:-1].astype(int)  # 去掉最后一个NaN
    
    # 准备特征矩阵（去掉站点名称和时间相关列）
    feature_cols = [col for col in df_features.columns if col not in target_columns + ['数据时间', '站点名称', '设备SN']]
    features = df_features[feature_cols].values
    
    # 处理NaN值
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
    print(f"特征形状: {features.shape}")
    print(f"特征列数: {len(feature_cols)}")
    
    return features, trend_labels, feature_cols, df_features['站点名称'].values

def train_and_save_no_onehot_model():
    """训练并保存无独热编码版本的模型"""
    print("="*80)
    print("训练并保存无独热编码版本的粉尘趋势预测模型")
    print("="*80)
    
    # 加载数据
    print("加载数据...")
    df = pd.read_excel('../dust.xls')
    
    # 创建无独热编码的特征
    features, trend_labels, feature_cols, site_names = create_features_without_onehot(df)
    
    # 初始化系统
    system = CorrectedMixedSitesTrendPrediction(threshold=0.03, test_ratio=0.2)
    
    # 划分训练测试集
    X_train, X_test, y_train, y_test, site_train, site_test = system.split_train_test(
        features, trend_labels, site_names
    )
    
    print(f"训练集大小: {X_train.shape}")
    print(f"测试集大小: {X_test.shape}")
    
    # 训练模型
    print("\n开始训练模型...")
    system.train_models(X_train, y_train, site_train)
    
    # 测试效果
    print("\n测试模型性能...")
    results = system.evaluate_on_test(X_test, y_test, site_test)
    
    # 打印结果
    print("\n测试结果:")
    for target, result in results.items():
        accuracy = result.get('overall_accuracy', 0)
        print(f"{target}: {accuracy:.4f}")
    
    # 保存模型
    config_name = "no_onehot"
    model_dir = f"trend_models_corrected_mixed_{config_name}"
    os.makedirs(model_dir, exist_ok=True)
    
    for target_name, model_info in system.trend_models.items():
        safe_target_name = target_name.replace('（', '_').replace('）', '').replace('ug/m3', 'ug_m3')
        with open(f"{model_dir}/{safe_target_name}_model.pkl", 'wb') as f:
            pickle.dump(model_info, f)
        print(f"保存模型: {model_dir}/{safe_target_name}_model.pkl")
    
    # 保存配置
    config = {
        'threshold': system.threshold,
        'test_ratio': system.test_ratio,
        'target_columns': system.target_columns,
        'feature_columns': feature_cols,
        'total_features': len(feature_cols),
        'description': '无独热编码版本的混合站点趋势预测模型'
    }
    
    with open(f"{model_dir}/config.json", 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    
    # 保存特征列信息
    with open(f"{model_dir}/feature_columns.json", 'w', encoding='utf-8') as f:
        json.dump(feature_cols, f, ensure_ascii=False, indent=2)
    
    print(f"\n模型已保存到 {model_dir}")
    print(f"特征数量: {len(feature_cols)}")
    print(f"配置已保存到 {model_dir}/config.json")
    print(f"特征列表已保存到 {model_dir}/feature_columns.json")
    
    return model_dir, results

if __name__ == "__main__":
    try:
        model_dir, results = train_and_save_no_onehot_model()
        print("\n训练和保存完成！")
        
        # 打印最终结果摘要
        print("\n最终模型性能摘要:")
        for target, result in results.items():
            accuracy = result.get('overall_accuracy', 0)
            print(f"  {target}: {accuracy:.4f}")
        
    except Exception as e:
        print(f"训练失败: {e}")
        import traceback
        traceback.print_exc()
