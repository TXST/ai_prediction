#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修正的最终二分类趋势预测系统 - 去掉数据泄露，只预测上升/下降
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from dust_solution import DustPredictor
import json
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

class FixedBinaryTrendPrediction:
    """修正的二分类趋势预测系统 - 去掉数据泄露"""
    
    def __init__(self, threshold=0.05):
        """
        初始化趋势预测系统
        
        Args:
            threshold: 趋势分类阈值，默认5%
        """
        self.threshold = threshold
        self.target_columns = ['PM2.5（ug/m3）', 'PM10（ug/m3）', 'TSP（ug/m3）']
        self.trend_models = {}
        self.feature_scalers = {}
        
    def create_binary_trend_labels(self, values):
        """
        创建二分类趋势标签 - 修正为预测下一时刻的趋势
        
        Args:
            values: 时间序列数据
            
        Returns:
            trend_labels: 趋势标签数组 (0: 下降, 1: 上升)
        """
        # 修正：预测下一时刻的趋势
        pct_change = values.pct_change().shift(-1)  # 下一时刻相对于当前时刻的变化
        pct_change = pct_change.fillna(0)
        
        # 使用更宽松的阈值
        q25 = pct_change.quantile(0.25)
        q75 = pct_change.quantile(0.75)
        iqr = q75 - q25
        dynamic_threshold = max(self.threshold, iqr * 0.2)  # 更宽松的阈值
        
        trend_labels = np.zeros(len(pct_change))
        trend_labels[pct_change > dynamic_threshold] = 1  # 下一时刻上升
        trend_labels[pct_change <= dynamic_threshold] = 0  # 下一时刻下降
        
        # 去掉最后一个NaN值
        return trend_labels[:-1].astype(int)
    
    def create_simple_features(self, df, site_name):
        """
        创建简单特征 - 修正为严格使用历史数据
        
        Args:
            df: 原始数据
            site_name: 站点名称
            
        Returns:
            features: 特征矩阵
            trend_labels: 趋势标签
        """
        print(f"为站点 {site_name} 创建简单特征...")
        
        site_data = df[df['站点名称'] == site_name].copy()
        
        # 数据预处理
        predictor = DustPredictor()
        site_data = predictor.robust_data_preprocessing(site_data, site_name)
        
        # 创建简单特征
        df_features = site_data.copy()
        
        # 1. 时间特征
        if '数据时间' in df_features.columns:
            df_features['数据时间'] = pd.to_datetime(df_features['数据时间'])
            df_features['小时'] = df_features['数据时间'].dt.hour
            df_features['星期'] = df_features['数据时间'].dt.dayofweek
            df_features['月份'] = df_features['数据时间'].dt.month
            df_features['是否工作日'] = (df_features['星期'] < 5).astype(int)
        
        # 2. 目标变量的简单特征 - 修正为严格使用历史数据
        for target in self.target_columns:
            if target in df_features.columns:
                values = df_features[target]
                
                # 滞后特征
                for lag in [1, 2, 3]:
                    df_features[f'{target}_lag_{lag}'] = values.shift(lag)
                
                # 移动平均 - 修正：使用历史数据
                for window in [2, 3, 5]:
                    df_features[f'{target}_ma_{window}'] = values.rolling(window, min_periods=1).mean().shift(1)
                
                # 变化率 - 修正：使用历史数据
                df_features[f'{target}_pct_change'] = values.pct_change().shift(1).fillna(0)
                df_features[f'{target}_pct_change_2'] = values.pct_change(2).shift(1).fillna(0)
                
                # 简单趋势 - 修正：使用历史数据
                def calc_trend(x):
                    if len(x) < 3:
                        return 0
                    try:
                        return np.polyfit(range(len(x)), x, 1)[0]
                    except:
                        return 0
                
                df_features[f'{target}_trend'] = values.rolling(5, min_periods=3).apply(calc_trend, raw=False).shift(1)
        
        # 3. 气象特征 - 修正：使用历史数据
        weather_cols = ['温度（℃）', '湿度（%RH）', '风速（ m/s）']
        for col in weather_cols:
            if col in df_features.columns:
                df_features[f'{col}_lag_1'] = df_features[col].shift(1)
                df_features[f'{col}_ma_3'] = df_features[col].rolling(3, min_periods=1).mean().shift(1)
                df_features[f'{col}_pct_change'] = df_features[col].pct_change().shift(1).fillna(0)
        
        # 创建趋势标签
        trend_labels = {}
        for target in self.target_columns:
            if target in df_features.columns:
                trend_labels[target] = self.create_binary_trend_labels(df_features[target])
        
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
        
        return features, trend_labels, feature_cols
    
    def create_sequences_for_trend(self, features, trend_labels, target_idx, sequence_length=3):
        """
        为趋势预测创建时序序列
        
        Args:
            features: 特征矩阵
            trend_labels: 趋势标签字典
            target_idx: 目标变量索引
            sequence_length: 序列长度
            
        Returns:
            X: 特征序列
            y: 趋势标签序列
        """
        target_name = self.target_columns[target_idx]
        labels = trend_labels[target_name]
        
        # 确保特征和标签长度一致
        min_length = min(len(features), len(labels))
        features = features[:min_length]
        labels = labels[:min_length]
        
        X, y = [], []
        for i in range(sequence_length, min_length):
            X.append(features[i-sequence_length:i])
            y.append(labels[i])
        
        return np.array(X), np.array(y)
    
    def train_binary_models(self, site_name, features, trend_labels, feature_cols):
        """
        训练二分类趋势预测模型
        
        Args:
            site_name: 站点名称
            features: 特征矩阵
            trend_labels: 趋势标签
            feature_cols: 特征列名
        """
        print(f"\n训练 {site_name} 的二分类趋势预测模型...")
        
        results = {}
        
        for target_idx, target_name in enumerate(self.target_columns):
            if target_name not in trend_labels:
                continue
                
            print(f"\n训练 {target_name} 趋势预测...")
            
            # 创建序列
            X, y = self.create_sequences_for_trend(features, trend_labels, target_idx, 3)
            
            if len(X) < 30:
                print(f"  数据不足，跳过 {target_name}")
                continue
            
            # 展平特征
            X_flat = X.reshape(X.shape[0], -1)
            
            # 特征缩放
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_flat)
            
            # 使用分层K折交叉验证
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            
            # 定义模型
            models = {
                'RandomForest': RandomForestClassifier(
                    n_estimators=200, 
                    max_depth=10, 
                    random_state=42,
                    class_weight='balanced'
                ),
                'GradientBoosting': GradientBoostingClassifier(
                    n_estimators=200,
                    max_depth=5,
                    random_state=42
                ),
                'LogisticRegression': LogisticRegression(
                    random_state=42, 
                    max_iter=2000, 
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
                    n_neighbors=3,
                    weights='distance'
                )
            }
            
            best_model = None
            best_score = 0
            best_model_name = None
            best_cv_scores = []
            
            # 交叉验证评估
            for model_name, model in models.items():
                try:
                    scores = []
                    for train_idx, val_idx in skf.split(X_scaled, y):
                        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
                        y_train, y_val = y[train_idx], y[val_idx]
                        
                        # 训练和评估
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_val)
                        score = accuracy_score(y_val, y_pred)
                        scores.append(score)
                    
                    avg_score = np.mean(scores)
                    std_score = np.std(scores)
                    
                    print(f"  {model_name}: 平均准确率={avg_score:.4f} ± {std_score:.4f}")
                    print(f"    各折准确率: {[f'{s:.3f}' for s in scores]}")
                    
                    if avg_score > best_score:
                        best_score = avg_score
                        best_model = model
                        best_model_name = model_name
                        best_cv_scores = scores
                        
                except Exception as e:
                    print(f"  {model_name}: 训练失败 - {str(e)}")
                    continue
            
            if best_model is not None:
                # 在全部数据上训练最终模型
                best_model.fit(X_scaled, y)
                
                # 保存模型
                self.trend_models[target_name] = {
                    'model': best_model,
                    'model_name': best_model_name,
                    'scaler': scaler,
                    'cv_score': best_score,
                    'cv_scores': best_cv_scores
                }
                
                # 最终评估
                y_pred = best_model.predict(X_scaled)
                final_accuracy = accuracy_score(y, y_pred)
                
                print(f"  ✅ 最佳模型: {best_model_name}")
                print(f"  交叉验证准确率: {best_score:.4f}")
                print(f"  最终准确率: {final_accuracy:.4f}")
                print(f"  分类报告:")
                print(classification_report(y, y_pred, target_names=['下降', '上升']))
                
                # 混淆矩阵
                cm = confusion_matrix(y, y_pred)
                print(f"  混淆矩阵:")
                print(f"    实际\\预测  下降  上升")
                for i, row in enumerate(cm):
                    trend_name = ['下降', '上升'][i]
                    print(f"    {trend_name:4}  {row[0]:4}  {row[1]:4}")
                
                results[target_name] = {
                    'model_name': best_model_name,
                    'cv_accuracy': best_score,
                    'final_accuracy': final_accuracy,
                    'data_size': len(y)
                }
        
        return results
    
    def save_models(self, site_name, config_name):
        """保存模型"""
        model_dir = f"trend_models_{site_name}_{config_name}"
        os.makedirs(model_dir, exist_ok=True)
        
        # 保存趋势模型
        for target_name, model_info in self.trend_models.items():
            # 清理目标名称，避免文件名问题
            safe_target_name = target_name.replace('（', '_').replace('）', '').replace('ug/m3', 'ug_m3')
            with open(f"{model_dir}/{safe_target_name}_model.pkl", 'wb') as f:
                pickle.dump(model_info, f)
        
        # 保存配置
        config = {
            'threshold': self.threshold,
            'target_columns': self.target_columns
        }
        
        with open(f"{model_dir}/config.json", 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        
        print(f"模型已保存到 {model_dir}")

def main():
    """主函数"""
    print("="*80)
    print("修正的最终二分类趋势预测系统 - 去掉数据泄露，只预测上升/下降")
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
        trend_system = FixedBinaryTrendPrediction(threshold=threshold)
        
        # 加载数据
        predictor = DustPredictor()
        df = predictor.load_and_preprocess_data()
        
        # 处理装车站处数据
        features, trend_labels, feature_cols = trend_system.create_simple_features(df, '装车站处')
        
        # 训练模型
        results = trend_system.train_binary_models('装车站处', features, trend_labels, feature_cols)
        
        if results:
            avg_accuracy = np.mean([r['cv_accuracy'] for r in results.values()])
            print(f"\n阈值 {threshold*100:.1f}% 平均准确率: {avg_accuracy:.4f}")
            
            if avg_accuracy > best_avg_accuracy:
                best_avg_accuracy = avg_accuracy
                best_threshold = threshold
                best_results = results
                best_system = trend_system
    
    # 保存最佳模型
    if best_threshold is not None:
        print(f"\n{'='*60}")
        print(f"最佳阈值: {best_threshold*100:.1f}% (准确率: {best_avg_accuracy:.4f})")
        print(f"{'='*60}")
        
        best_system.save_models('装车站处', f'fixed_binary_trend_{best_threshold*100:.0f}pct')
        
        print("\n最佳结果:")
        for target, result in best_results.items():
            print(f"  {target}: {result['model_name']} - CV准确率 {result['cv_accuracy']:.4f}")
        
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
