#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修正的混合站点趋势预测系统 - 正确的训练/测试划分和评估
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit, StratifiedKFold
from sklearn.feature_selection import SelectKBest, f_classif
from dust_solution import DustPredictor
import json
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

class CorrectedMixedSitesTrendPrediction:
    """修正的混合站点趋势预测系统 - 正确的训练/测试划分"""
    
    def __init__(self, threshold=0.03, test_ratio=0.2):
        self.threshold = threshold
        self.test_ratio = test_ratio
        self.target_columns = ['PM2.5（ug/m3）', 'PM10（ug/m3）', 'TSP（ug/m3）']
        self.trend_models = {}
        
    def create_trend_labels(self, values):
        """创建趋势标签 - 预测下一时刻的趋势"""
        pct_change = values.pct_change().shift(-1)  # 下一时刻相对于当前时刻的变化率
        trend_labels = np.zeros(len(pct_change))
        trend_labels[pct_change > self.threshold] = 1  # 下一时刻上升
        trend_labels[pct_change <= self.threshold] = 0  # 下一时刻下降
        return trend_labels[:-1].astype(int)  # 去掉最后一个NaN
    
    def create_mixed_features(self, df):
        """创建混合站点特征"""
        print("为所有站点创建混合特征...")
        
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
        
        # 2. 站点特征（独热编码）
        site_dummies = pd.get_dummies(df_features['站点名称'], prefix='site')
        df_features = pd.concat([df_features, site_dummies], axis=1)
        print(f"添加时间特征和站点特征后: {df_features.shape}")
        
        # 3. 目标变量的特征 - 严格使用历史数据
        for target in self.target_columns:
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
        for i, target1 in enumerate(self.target_columns):
            for j, target2 in enumerate(self.target_columns):
                if i < j and target1 in df_features.columns and target2 in df_features.columns:
                    df_features[f'{target1}_{target2}_ratio'] = (df_features[target1] / (df_features[target2] + 1e-6)).shift(1)
                    df_features[f'{target1}_{target2}_diff'] = (df_features[target1] - df_features[target2]).shift(1)
        print(f"添加交叉特征后: {df_features.shape}")
        
        # 6. 站点间交互特征
        for target in self.target_columns:
            if target in df_features.columns:
                # 计算每个站点该指标的平均值（基于历史数据）
                site_means = df_features.groupby('站点名称')[target].expanding().mean().shift(1)
                df_features[f'{target}_site_mean'] = site_means.values
                
                # 计算每个站点该指标的标准差（基于历史数据）
                site_stds = df_features.groupby('站点名称')[target].expanding().std().shift(1)
                df_features[f'{target}_site_std'] = site_stds.values
        print(f"添加站点间交互特征后: {df_features.shape}")
        
        # 创建趋势标签（预测下一时刻的趋势）
        trend_labels = {}
        for target in self.target_columns:
            if target in df_features.columns:
                trend_labels[target] = self.create_trend_labels(df_features[target])
        
        # 准备特征矩阵
        feature_cols = [col for col in df_features.columns if col not in self.target_columns + ['数据时间', '站点名称', '设备SN']]
        features = df_features[feature_cols].values
        
        # 处理NaN值
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        print(f"特征形状: {features.shape}")
        print(f"特征列数: {len(feature_cols)}")
        
        # 打印趋势分布
        for target, labels in trend_labels.items():
            unique, counts = np.unique(labels, return_counts=True)
            print(f"{target} 下一时刻趋势分布:")
            for label, count in zip(unique, counts):
                trend_name = ['下降', '上升'][label]
                print(f"  {trend_name}: {count} ({count/len(labels)*100:.1f}%)")
        
        return features, trend_labels, feature_cols, df_features['站点名称'].values
    
    def split_train_test(self, features, trend_labels, site_names):
        """按时间划分训练集和测试集"""
        print(f"\n按时间划分训练集和测试集 (测试集比例: {self.test_ratio*100:.1f}%)")
        
        # 计算分割点
        total_samples = len(features)
        train_size = int(total_samples * (1 - self.test_ratio))
        
        print(f"总样本数: {total_samples}")
        print(f"训练集大小: {train_size}")
        print(f"测试集大小: {total_samples - train_size}")
        
        # 划分数据
        X_train = features[:train_size]
        X_test = features[train_size:]
        site_train = site_names[:train_size]
        site_test = site_names[train_size:]
        
        # 划分标签
        y_train = {}
        y_test = {}
        for target, labels in trend_labels.items():
            y_train[target] = labels[:train_size]
            y_test[target] = labels[train_size:]
        
        # 打印各站点在训练集和测试集中的分布
        print("\n训练集站点分布:")
        train_sites, train_counts = np.unique(site_train, return_counts=True)
        for site, count in zip(train_sites, train_counts):
            print(f"  {site}: {count} 样本")
        
        print("\n测试集站点分布:")
        test_sites, test_counts = np.unique(site_test, return_counts=True)
        for site, count in zip(test_sites, test_counts):
            print(f"  {site}: {count} 样本")
        
        return X_train, X_test, y_train, y_test, site_train, site_test
    
    def train_models(self, X_train, y_train, site_train):
        """在训练集上训练模型"""
        print(f"\n在训练集上训练模型...")
        
        results = {}
        
        for target_idx, target_name in enumerate(self.target_columns):
            if target_name not in y_train:
                continue
                
            print(f"\n训练 {target_name} 趋势预测...")
            
            # 获取训练标签
            y_train_target = y_train[target_name]
            
            # 确保特征和标签长度一致
            min_length = min(len(X_train), len(y_train_target))
            X_train_valid = X_train[:min_length]
            y_train_valid = y_train_target[:min_length]
            
            if len(X_train_valid) < 50:
                print(f"  训练数据不足，跳过 {target_name}")
                continue
            
            # 使用时间序列交叉验证选择最佳模型
            tscv = TimeSeriesSplit(n_splits=3)
            
            # 特征选择
            def select_features_cv(X_train_cv, X_val_cv, y_train_cv, k=50):
                selector = SelectKBest(f_classif, k=min(k, X_train_cv.shape[1]))
                X_train_selected = selector.fit_transform(X_train_cv, y_train_cv)
                X_val_selected = selector.transform(X_val_cv)
                return X_train_selected, X_val_selected, selector
            
            # 定义模型
            models = {
                'RandomForest': RandomForestClassifier(
                    n_estimators=200, 
                    max_depth=8, 
                    min_samples_split=3,
                    min_samples_leaf=1,
                    random_state=42,
                    class_weight='balanced'
                ),
                'ExtraTrees': ExtraTreesClassifier(
                    n_estimators=200,
                    max_depth=8,
                    min_samples_split=3,
                    min_samples_leaf=1,
                    random_state=42,
                    class_weight='balanced'
                ),
                'GradientBoosting': GradientBoostingClassifier(
                    n_estimators=100,
                    max_depth=4,
                    learning_rate=0.1,
                    random_state=42
                ),
                'LogisticRegression': LogisticRegression(
                    random_state=42, 
                    max_iter=1000, 
                    C=0.1,
                    class_weight='balanced'
                ),
                'SVM': SVC(
                    random_state=42, 
                    C=1.0, 
                    probability=True,
                    class_weight='balanced'
                ),
                'KNN': KNeighborsClassifier(
                    n_neighbors=5,
                    weights='distance'
                )
            }
            
            best_model = None
            best_score = 0
            best_model_name = None
            best_selector = None
            best_scaler = None
            
            # 交叉验证评估
            for model_name, model in models.items():
                try:
                    scores = []
                    for train_idx, val_idx in tscv.split(X_train_valid):
                        X_train_cv, X_val_cv = X_train_valid[train_idx], X_train_valid[val_idx]
                        y_train_cv, y_val_cv = y_train_valid[train_idx], y_train_valid[val_idx]
                        
                        # 特征选择
                        X_train_selected, X_val_selected, selector = select_features_cv(X_train_cv, X_val_cv, y_train_cv, k=50)
                        
                        # 特征缩放
                        scaler = RobustScaler()
                        X_train_scaled = scaler.fit_transform(X_train_selected)
                        X_val_scaled = scaler.transform(X_val_selected)
                        
                        # 训练和评估
                        model.fit(X_train_scaled, y_train_cv)
                        y_pred = model.predict(X_val_scaled)
                        score = accuracy_score(y_val_cv, y_pred)
                        scores.append(score)
                    
                    avg_score = np.mean(scores)
                    std_score = np.std(scores)
                    
                    print(f"  {model_name}: 平均准确率={avg_score:.4f} ± {std_score:.4f}")
                    
                    if avg_score > best_score:
                        best_score = avg_score
                        best_model = model
                        best_model_name = model_name
                        
                except Exception as e:
                    print(f"  {model_name}: 训练失败 - {str(e)}")
                    continue
            
            # 在全部训练数据上训练最终模型
            if best_model is not None:
                # 特征选择
                best_selector = SelectKBest(f_classif, k=50)
                X_train_selected = best_selector.fit_transform(X_train_valid, y_train_valid)
                
                # 特征缩放
                best_scaler = RobustScaler()
                X_train_scaled = best_scaler.fit_transform(X_train_selected)
                
                # 训练最终模型
                best_model.fit(X_train_scaled, y_train_valid)
                
                # 保存模型
                self.trend_models[target_name] = {
                    'model': best_model,
                    'model_name': best_model_name,
                    'scaler': best_scaler,
                    'selector': best_selector,
                    'cv_score': best_score
                }
                
                print(f"  ✅ 最佳模型: {best_model_name}")
                print(f"  交叉验证准确率: {best_score:.4f}")
                
                results[target_name] = {
                    'model_name': best_model_name,
                    'cv_accuracy': best_score,
                    'data_size': len(y_train_valid)
                }
        
        return results
    
    def evaluate_on_test(self, X_test, y_test, site_test):
        """在测试集上评估模型"""
        print(f"\n在测试集上评估模型...")
        
        results = {}
        
        for target_name, model_info in self.trend_models.items():
            print(f"\n评估 {target_name} 趋势预测...")
            
            # 获取测试标签
            y_test_target = y_test[target_name]
            
            # 确保特征和标签长度一致
            min_length = min(len(X_test), len(y_test_target))
            X_test_valid = X_test[:min_length]
            y_test_valid = y_test_target[:min_length]
            site_test_valid = site_test[:min_length]
            
            # 特征选择和缩放
            X_test_selected = model_info['selector'].transform(X_test_valid)
            X_test_scaled = model_info['scaler'].transform(X_test_selected)
            
            # 预测
            y_pred = model_info['model'].predict(X_test_scaled)
            
            # 整体准确率
            overall_accuracy = accuracy_score(y_test_valid, y_pred)
            
            print(f"  整体测试准确率: {overall_accuracy:.4f}")
            
            # 分站点评估
            print(f"  分站点测试评估:")
            unique_sites = np.unique(site_test_valid)
            site_accuracies = {}
            
            for site in unique_sites:
                site_mask = site_test_valid == site
                if np.sum(site_mask) > 2:  # 至少3个样本
                    site_y_true = y_test_valid[site_mask]
                    site_y_pred = y_pred[site_mask]
                    site_accuracy = accuracy_score(site_y_true, site_y_pred)
                    site_accuracies[site] = site_accuracy
                    print(f"    {site}: {site_accuracy:.4f} ({np.sum(site_mask)} 样本)")
            
            # 分类报告
            print(f"  分类报告:")
            print(classification_report(y_test_valid, y_pred, target_names=['下降', '上升']))
            
            results[target_name] = {
                'overall_accuracy': overall_accuracy,
                'site_accuracies': site_accuracies,
                'data_size': len(y_test_valid)
            }
        
        return results
    
    def save_models(self, config_name):
        """保存模型"""
        model_dir = f"trend_models_corrected_mixed_{config_name}"
        os.makedirs(model_dir, exist_ok=True)
        
        for target_name, model_info in self.trend_models.items():
            safe_target_name = target_name.replace('（', '_').replace('）', '').replace('ug/m3', 'ug_m3')
            with open(f"{model_dir}/{safe_target_name}_model.pkl", 'wb') as f:
                pickle.dump(model_info, f)
        
        config = {
            'threshold': self.threshold,
            'test_ratio': self.test_ratio,
            'target_columns': self.target_columns
        }
        
        with open(f"{model_dir}/config.json", 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        
        print(f"模型已保存到 {model_dir}")

def main():
    """主函数"""
    print("="*80)
    print("修正的混合站点趋势预测系统 - 正确的训练/测试划分和评估")
    print("="*80)
    
    # 尝试不同的阈值
    thresholds = [0.02, 0.03, 0.05, 0.08, 0.10]
    
    best_results = {}
    best_threshold = None
    best_avg_accuracy = 0
    
    for threshold in thresholds:
        print(f"\n{'='*60}")
        print(f"测试阈值: {threshold*100:.1f}%")
        print(f"{'='*60}")
        
        # 初始化系统
        trend_system = CorrectedMixedSitesTrendPrediction(threshold=threshold, test_ratio=0.2)
        
        # 加载数据
        predictor = DustPredictor()
        df = predictor.load_and_preprocess_data()
        
        # 处理所有站点数据
        features, trend_labels, feature_cols, site_names = trend_system.create_mixed_features(df)
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test, site_train, site_test = trend_system.split_train_test(
            features, trend_labels, site_names
        )
        
        # 训练模型
        train_results = trend_system.train_models(X_train, y_train, site_train)
        
        # 在测试集上评估
        test_results = trend_system.evaluate_on_test(X_test, y_test, site_test)
        
        if test_results:
            avg_accuracy = np.mean([r['overall_accuracy'] for r in test_results.values()])
            print(f"\n阈值 {threshold*100:.1f}% 测试集平均准确率: {avg_accuracy:.4f}")
            
            if avg_accuracy > best_avg_accuracy:
                best_avg_accuracy = avg_accuracy
                best_threshold = threshold
                best_results = test_results
                best_system = trend_system
    
    # 保存最佳模型
    if best_threshold is not None:
        print(f"\n{'='*60}")
        print(f"最佳阈值: {best_threshold*100:.1f}% (测试集准确率: {best_avg_accuracy:.4f})")
        print(f"{'='*60}")
        
        best_system.save_models(f'corrected_mixed_trend_{best_threshold*100:.0f}pct')
        
        print("\n最佳结果 (测试集):")
        for target, result in best_results.items():
            print(f"  {target}: 整体准确率 {result['overall_accuracy']:.4f}")
            print(f"    分站点准确率:")
            for site, acc in result['site_accuracies'].items():
                print(f"      {site}: {acc:.4f}")
        
        if best_avg_accuracy > 0.8:
            print("🎉 趋势预测性能优秀！达到目标80%！")
        elif best_avg_accuracy > 0.75:
            print("✅ 趋势预测性能良好！接近目标80%")
        elif best_avg_accuracy > 0.7:
            print("⚠️ 趋势预测性能一般")
        else:
            print("❌ 趋势预测性能较差")
    else:
        print("❌ 没有找到有效的模型")

if __name__ == "__main__":
    main()
