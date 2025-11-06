#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
粉尘预测器 - 基于修正的混合站点趋势预测系统
"""

import numpy as np
import pandas as pd
import pickle
import json
import os
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

class DustPredictor:
    """粉尘趋势预测器 - 基于修正的混合站点趋势预测系统"""
    
    def __init__(self, model_dir: str, config_path: str = None):
        self.model_dir = model_dir
        self.target_columns = ['PM2.5（ug/m3）', 'PM10（ug/m3）', 'TSP（ug/m3）']
        self.models = {}
        self.scalers = {}
        self.configs = {}
        self.threshold = 0.03  # 趋势分类阈值
        self.test_ratio = 0.2  # 测试集比例
        
        # 默认配置（基于corrected_mixed_sites_trend_prediction.py）
        self.default_configs = {
            'threshold': 0.03,
            'test_ratio': 0.2,
            'target_columns': self.target_columns,
            'feature_selection_k': 50,
            'models': {
                'RandomForest': {
                    'n_estimators': 200,
                    'max_depth': 8,
                    'min_samples_split': 3,
                    'min_samples_leaf': 1,
                    'random_state': 42,
                    'class_weight': 'balanced'
                },
                'ExtraTrees': {
                    'n_estimators': 200,
                    'max_depth': 8,
                    'min_samples_split': 3,
                    'min_samples_leaf': 1,
                    'random_state': 42,
                    'class_weight': 'balanced'
                },
                'GradientBoosting': {
                    'n_estimators': 100,
                    'max_depth': 4,
                    'learning_rate': 0.1,
                    'random_state': 42
                },
                'LogisticRegression': {
                    'random_state': 42,
                    'max_iter': 1000,
                    'C': 0.1,
                    'class_weight': 'balanced'
                },
                'SVM': {
                    'random_state': 42,
                    'C': 1.0,
                    'probability': True,
                    'class_weight': 'balanced'
                },
                'KNN': {
                    'n_neighbors': 5,
                    'weights': 'distance'
                }
            }
        }
        
        # 加载配置
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                self.configs = json.load(f)
        else:
            self.configs = self.default_configs
        
        self._load_models()
    
    def _load_models(self):
        """加载预训练模型"""
        print("加载粉尘预测模型...")
        
        for target in self.target_columns:
            try:
                # 加载模型
                safe_target_name = target.replace('（', '_').replace('）', '').replace('ug/m3', 'ug_m3')
                model_path = os.path.join(self.model_dir, f"{safe_target_name}_model.pkl")
                
                if os.path.exists(model_path):
                    with open(model_path, 'rb') as f:
                        model_info = pickle.load(f)
                    
                    self.models[target] = {
                        'model': model_info['model'],
                        'model_name': model_info.get('model_name', 'Unknown'),
                        'scaler': model_info['scaler'],
                        'selector': model_info.get('selector'),
                        'cv_score': model_info.get('cv_score', 0.0)
                    }
                    
                    print(f"✅ 加载 {target} 模型成功: {model_info.get('model_name', 'Unknown')}")
                    print(f"  交叉验证准确率: {model_info.get('cv_score', 0.0):.4f}")
                else:
                    print(f"❌ 未找到 {target} 模型文件: {model_path}")
                    
            except Exception as e:
                print(f"❌ 加载 {target} 模型失败: {str(e)}")
    
    def create_mixed_features(self, data: pd.DataFrame, site_name: str = "unknown") -> np.ndarray:
        """创建混合站点特征 - 基于corrected_mixed_sites_trend_prediction.py"""
        print("为所有站点创建混合特征...")
        
        # 确保数据是DataFrame
        if isinstance(data, dict):
            df_features = pd.DataFrame([data])
        else:
            df_features = data.copy()
        print(f"初始数据形状: {df_features.shape}")
        
        # 添加时间戳
        if 'timestamp' in df_features.columns:
            df_features['数据时间'] = pd.to_datetime(df_features['timestamp'])
        else:
            df_features['数据时间'] = pd.Timestamp.now()
        
        # 添加站点信息
        df_features['站点名称'] = site_name
        print(f"添加时间和站点信息后: {df_features.shape}")
        
        # 添加缺失的基础预处理特征（log, diff, scaled）
        from sklearn.preprocessing import RobustScaler
        
        # 预处理特征：对数变换
        for target in self.target_columns:
            if target in df_features.columns:
                # 对数变换
                df_features[f'{target}_log'] = np.log(df_features[target] + 1e-6)
        
        # 预处理特征：差分变换
        for target in self.target_columns:
            if target in df_features.columns:
                df_features[f'{target}_diff'] = df_features[target].diff(1)
        
        # 预处理特征：标准化
        for target in self.target_columns:
            if target in df_features.columns:
                scaler = RobustScaler()
                # 对于单条数据，直接使用当前值进行标准化
                if len(df_features) == 1:
                    df_features[f'{target}_scaled'] = 0.0  # 标准化后为0
                else:
                    df_features[f'{target}_scaled'] = scaler.fit_transform(df_features[[target]])
        
        print(f"添加预处理特征后: {df_features.shape}")
        
        # 1. 时间特征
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
        print(f"添加时间特征后: {df_features.shape}")
        
        # 2. 站点特征（去掉独热编码）
        # 注意：这里跳过了独热编码部分！
        # # 2. 站点特征（独热编码）- 已注释掉
        # site_dummies = pd.get_dummies(df_features['站点名称'], prefix='site')
        # df_features = pd.concat([df_features, site_dummies], axis=1)
        print(f"添加时间特征后（无独热编码）: {df_features.shape}")
        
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
                try:
                    site_means = df_features.groupby('站点名称')[target].expanding().mean().shift(1)
                    df_features[f'{target}_site_mean'] = site_means.values
                except:
                    # 如果groupby失败（比如只有单条数据），使用当前值
                    df_features[f'{target}_site_mean'] = df_features[target]
                
                # 计算每个站点该指标的标准差（基于历史数据）
                try:
                    site_stds = df_features.groupby('站点名称')[target].expanding().std().shift(1)
                    df_features[f'{target}_site_std'] = site_stds.values
                except:
                    # 如果groupby失败（比如只有单条数据），使用0
                    df_features[f'{target}_site_std'] = 0.0
        print(f"添加站点间交互特征后: {df_features.shape}")
        
        # 准备特征矩阵 - 按照模型期望的特征顺序
        # 尝试从模型目录加载特征列配置文件
        feature_config_path = os.path.join(self.model_dir, 'feature_columns.json')
        expected_feature_cols = None
        
        if os.path.exists(feature_config_path):
            try:
                import json
                with open(feature_config_path, 'r', encoding='utf-8') as f:
                    expected_feature_cols = json.load(f)
                print(f"加载期望特征列: {len(expected_feature_cols)} 个特征")
            except Exception as e:
                print(f"无法加载特征配置文件: {e}")
        
        if expected_feature_cols is not None:
            # 按期望的顺序和列名选择特征
            available_features = []
            missing_features = []
            
            for expected_col in expected_feature_cols:
                if expected_col in df_features.columns:
                    available_features.append(expected_col)
                else:
                    missing_features.append(expected_col)
            
            if missing_features:
                print(f"警告: 缺少 {len(missing_features)} 个期望特征: {missing_features[:5]}...")
            
            # 用0填充缺失的特征
            for missing_col in missing_features:
                df_features[missing_col] = 0.0
            
            # 按期望顺序选择特征
            feature_cols = expected_feature_cols
        else:
            # 回退到默认方式
            feature_cols = [col for col in df_features.columns if col not in self.target_columns + ['数据时间', '站点名称', '设备SN']]
        
        print(f"最终特征列数: {len(feature_cols)}")
        
        # 在创建特征矩阵前，先处理DataFrame中的NaN
        df_features[feature_cols] = df_features[feature_cols].fillna(0)
        
        features = df_features[feature_cols].values
        
        # 处理NaN值
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        print(f"最终特征形状: {features.shape}")
        
        return features
    
    def predict_trend(self, data: pd.DataFrame, target: str, site_name: str = "unknown") -> Dict:
        """预测趋势"""
        if target not in self.models:
            return {"error": f"模型 {target} 未加载"}
        
        try:
            # 创建特征
            features = self.create_mixed_features(data, site_name)
            if len(features) == 0:
                return {"error": "无法创建特征"}
            
            # 使用模型进行预测
            model_info = self.models[target]
            scaler = model_info['scaler']
            selector = model_info.get('selector')
            
            # 特征选择（如果存在）
            if selector is not None:
                features_selected = selector.transform(features)
            else:
                features_selected = features
            
            # 标准化特征
            features_scaled = scaler.transform(features_selected)
            
            # 预测趋势
            predictions = model_info['model'].predict(features_scaled)
            probabilities = None
            
            # 如果模型支持概率预测
            if hasattr(model_info['model'], 'predict_proba'):
                probabilities = model_info['model'].predict_proba(features_scaled)
            
            # 转换预测结果
            trend_labels = []
            confidences = []
            
            for i, pred in enumerate(predictions):
                trend = "上升" if pred == 1 else "下降"
                trend_labels.append(trend)
                
                if probabilities is not None:
                    confidence = float(max(probabilities[i]))
                else:
                    confidence = 0.8  # 默认置信度
                confidences.append(confidence)
            
            return {
                "trends": trend_labels,
                "confidences": confidences,
                "predictions": predictions.tolist(),
                "model_name": model_info['model_name'],
                "cv_score": model_info.get('cv_score', 0.0),
                "model_loaded": True
            }
            
        except Exception as e:
            return {"error": f"预测失败: {str(e)}"}
    
    def predict_all_trends(self, data: pd.DataFrame, site_name: str = "unknown") -> Dict:
        """预测所有目标的趋势"""
        results = {}
        
        for target in self.target_columns:
            if target in self.models:
                result = self.predict_trend(data, target, site_name)
                results[target] = result
            else:
                results[target] = {"error": f"模型 {target} 未加载"}
        
        return results
    
    def is_model_loaded(self, target: str) -> bool:
        """检查模型是否已加载"""
        return target in self.models
