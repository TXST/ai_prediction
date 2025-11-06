#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试去掉独热编码对训练效果的影响
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

import pandas as pd
import numpy as np
from corrected_mixed_sites_trend_prediction import CorrectedMixedSitesTrendPrediction
import warnings
warnings.filterwarnings('ignore')

def create_features_without_time_features(df):
    """不包含时间特征的特征创建函数（只保留原始数据时间）"""
    print("为所有站点创建混合特征（无时间特征）...")
    
    # 从原始类复制特征创建逻辑，但去掉时间特征部分
    from dust_solution import DustPredictor
    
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
    
    # 注意：这里跳过了时间特征部分！
    # # 1. 时间特征 - 已注释掉，只保留原始"数据时间"列
    
    # 注意：这里也跳过了独热编码部分！
    # # 2. 站点特征（独热编码）- 已注释掉
    print(f"跳过时间特征和独热编码后: {df_features.shape}")
    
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

def create_features_without_site_interaction(df):
    """不包含站点间交互特征的特征创建函数"""
    print("为所有站点创建混合特征（无站点间交互特征）...")
    
    # 从原始类复制特征创建逻辑，但去掉站点间交互特征部分
    from dust_solution import DustPredictor
    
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
    
    # 3-5. 其余特征创建逻辑与原版相同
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
    
    # 注意：这里跳过了站点间交互特征部分！
    # # 6. 站点间交互特征 - 已注释掉
    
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

def create_features_without_onehot(df):
    """不包含独热编码的特征创建函数"""
    print("为所有站点创建混合特征（无独热编码）...")
    
    # 从原始类复制特征创建逻辑，但去掉独热编码部分
    from dust_solution import DustPredictor
    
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
    # site_dummies = pd.get_dummies(df_features['站点名称'], prefix='site')
    # df_features = pd.concat([df_features, site_dummies], axis=1)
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
    
    # 准备特征矩阵（去掉站点名称和站点相关列）
    feature_cols = [col for col in df_features.columns if col not in target_columns + ['数据时间', '站点名称', '设备SN']]
    features = df_features[feature_cols].values
    
    # 处理NaN值
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
    print(f"特征形状: {features.shape}")
    print(f"特征列数: {len(feature_cols)}")
    
    return features, trend_labels, feature_cols, df_features['站点名称'].values

def test_all_versions():
    """对比原始版本、无独热编码版本、无时间特征版本的训练效果"""
    
    # 加载数据
    print("加载数据...")
    df = pd.read_excel('../dust.xls')
    
    # 测试1：使用原始版本（有独热编码）
    print("\n" + "="*60)
    print("测试1：使用原始版本（有独热编码）")
    print("="*60)
    
    system_with_onehot = CorrectedMixedSitesTrendPrediction()
    features_with, trend_labels_with, feature_cols_with, site_names_with = system_with_onehot.create_mixed_features(df)
    
    # 划分训练测试集
    X_train_with, X_test_with, y_train_with, y_test_with, site_train_with, site_test_with = system_with_onehot.split_train_test(
        features_with, trend_labels_with, site_names_with
    )
    
    # 训练模型
    system_with_onehot.train_models(X_train_with, y_train_with, site_train_with)
    
    # 测试效果
    results_with_onehot = system_with_onehot.evaluate_on_test(X_test_with, y_test_with, site_test_with)
    
    # 测试2：使用修改版本（无独热编码）
    print("\n" + "="*60)
    print("测试2：使用修改版本（无独热编码）")
    print("="*60)
    
    features_without, trend_labels_without, feature_cols_without, site_names_without = create_features_without_onehot(df)
    
    # 划分训练测试集
    system_without = CorrectedMixedSitesTrendPrediction()
    X_train_without, X_test_without, y_train_without, y_test_without, site_train_without, site_test_without = system_without.split_train_test(
        features_without, trend_labels_without, site_names_without
    )
    
    # 训练模型
    system_without.train_models(X_train_without, y_train_without, site_train_without)
    
    # 测试效果
    results_without_onehot = system_without.evaluate_on_test(X_test_without, y_test_without, site_test_without)
    
    # 测试3：使用修改版本（无时间特征）
    print("\n" + "="*60)
    print("测试3：使用修改版本（无时间特征）")
    print("="*60)
    
    features_without_time, trend_labels_without_time, feature_cols_without_time, site_names_without_time = create_features_without_time_features(df)
    
    # 划分训练测试集
    system_without_time = CorrectedMixedSitesTrendPrediction()
    X_train_without_time, X_test_without_time, y_train_without_time, y_test_without_time, site_train_without_time, site_test_without_time = system_without_time.split_train_test(
        features_without_time, trend_labels_without_time, site_names_without_time
    )
    
    # 训练模型
    system_without_time.train_models(X_train_without_time, y_train_without_time, site_train_without_time)
    
    # 测试效果
    results_without_time = system_without_time.evaluate_on_test(X_test_without_time, y_test_without_time, site_test_without_time)
    
    # 测试4：使用修改版本（无站点间交互特征）
    print("\n" + "="*60)
    print("测试4：使用修改版本（无站点间交互特征）")
    print("="*60)
    
    features_without_site, trend_labels_without_site, feature_cols_without_site, site_names_without_site = create_features_without_site_interaction(df)
    
    # 划分训练测试集
    system_without_site = CorrectedMixedSitesTrendPrediction()
    X_train_without_site, X_test_without_site, y_train_without_site, y_test_without_site, site_train_without_site, site_test_without_site = system_without_site.split_train_test(
        features_without_site, trend_labels_without_site, site_names_without_site
    )
    
    # 训练模型
    system_without_site.train_models(X_train_without_site, y_train_without_site, site_train_without_site)
    
    # 测试效果
    results_without_site = system_without_site.evaluate_on_test(X_test_without_site, y_test_without_site, site_test_without_site)
    
    # 对比结果
    print("\n" + "="*60)
    print("对比结果")
    print("="*60)
    
    print(f"原始版本特征数: {features_with.shape[1]}")
    print(f"无独热编码特征数: {features_without.shape[1]}")
    print(f"无时间特征特征数: {features_without_time.shape[1]}")
    print(f"无站点间交互特征数: {features_without_site.shape[1]}")
    
    print(f"原始 → 无独热编码差异: {features_with.shape[1] - features_without.shape[1]}")
    print(f"原始 → 无时间特征差异: {features_with.shape[1] - features_without_time.shape[1]}")
    print(f"原始 → 无站点间交互差异: {features_with.shape[1] - features_without_site.shape[1]}")
    print(f"无独热编码 → 无站点间交互差异: {features_without.shape[1] - features_without_site.shape[1]}")
    
    print("\n各目标变量测试集准确率对比:")
    for target in trend_labels_with.keys():
        if (target in results_with_onehot and target in results_without_onehot and 
            target in results_without_time and target in results_without_site):
            acc_original = results_with_onehot[target].get('overall_accuracy', 0)
            acc_no_onehot = results_without_onehot[target].get('overall_accuracy', 0)
            acc_no_time = results_without_time[target].get('overall_accuracy', 0)
            acc_no_site = results_without_site[target].get('overall_accuracy', 0)
            
            print(f"\n{target}:")
            print(f"  原始版本（有独热编码）: {acc_original:.4f}")
            print(f"  无独热编码版本:      {acc_no_onehot:.4f}")
            print(f"  无时间特征版本:      {acc_no_time:.4f}")
            print(f"  无站点间交互版本:    {acc_no_site:.4f}")
            
            diff_no_onehot = acc_no_onehot - acc_original
            diff_no_time = acc_no_time - acc_original
            diff_no_site = acc_no_site - acc_original
            diff_time_vs_onehot = acc_no_time - acc_no_onehot
            diff_site_vs_onehot = acc_no_site - acc_no_onehot
            diff_site_vs_time = acc_no_site - acc_no_time
            
            if acc_original > 0:
                print(f"  无独热编码 vs 原始: {diff_no_onehot:+.4f} ({diff_no_onehot/acc_original*100:+.1f}%)")
                print(f"  无时间特征 vs 原始: {diff_no_time:+.4f} ({diff_no_time/acc_original*100:+.1f}%)")
                print(f"  无站点间交互 vs 原始: {diff_no_site:+.4f} ({diff_no_site/acc_original*100:+.1f}%)")
            if acc_no_onehot > 0:
                print(f"  无时间特征 vs 无独热编码: {diff_time_vs_onehot:+.4f} ({diff_time_vs_onehot/acc_no_onehot*100:+.1f}%)")
                print(f"  无站点间交互 vs 无独热编码: {diff_site_vs_onehot:+.4f} ({diff_site_vs_onehot/acc_no_onehot*100:+.1f}%)")
            if acc_no_time > 0:
                print(f"  无站点间交互 vs 无时间特征: {diff_site_vs_time:+.4f} ({diff_site_vs_time/acc_no_time*100:+.1f}%)")
    
    return results_with_onehot, results_without_onehot, results_without_time, results_without_site

if __name__ == "__main__":
    try:
        results_original, results_no_onehot, results_no_time, results_no_site = test_all_versions()
        print("\n测试完成！")
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
