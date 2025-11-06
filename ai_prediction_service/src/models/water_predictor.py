#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
水质预测器 - 基于前序数据NAS解决方案
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
import joblib
import json
import os
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class SimpleLSTMModel(nn.Module):
    """简化的LSTM模型"""
    
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.3):
        super(SimpleLSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x, hidden=None):
        if hidden is None:
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            hidden = (h0, c0)
        
        lstm_out, hidden = self.lstm(x, hidden)
        out = self.fc(lstm_out[:, -1, :])
        return out, hidden

class WaterPredictor:
    """水质预测器 - 基于前序数据NAS解决方案"""
    
    def __init__(self, model_dir: str, config_path: str = None):
        self.model_dir = model_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        self.scalers = {}
        self.configs = {}
        self.target_columns = ['COD', 'PH', '氨氮', 'NTU', '电导率']
        self.feature_columns = ['PH1', 'COD1', 'NTU1', 'PH2', 'NTU2', 'COD2', 'NTU3', 'COD3', 
                               'NTU4', 'NTU5', 'NTU6', 'NTU7', 'NTU8', 'NTU9', 'NTU10', 'NTU11', 'NTU12']
        
        # 默认配置（基于forward_nas_solution.py的优化配置）
        self.default_configs = {
            'COD': {
                'sequence_length': 14,
                'hidden_size': 128,
                'num_layers': 1,
                'dropout': 0.5,
                'learning_rate': 0.001,
                'batch_size': 8,
                'weight_decay': 0.001,
                'scaler_type': 'robust'
            },
            'PH': {
                'sequence_length': 7,
                'hidden_size': 96,
                'num_layers': 3,
                'dropout': 0.3,
                'learning_rate': 0.005,
                'batch_size': 32,
                'weight_decay': 0.001,
                'scaler_type': 'standard'
            },
            '氨氮': {
                'sequence_length': 12,
                'hidden_size': 96,
                'num_layers': 1,
                'dropout': 0.5,
                'learning_rate': 0.001,
                'batch_size': 8,
                'weight_decay': 0.001,
                'scaler_type': 'standard'
            },
            'NTU': {
                'sequence_length': 21,
                'hidden_size': 256,
                'num_layers': 1,
                'dropout': 0.3,
                'learning_rate': 0.001,
                'batch_size': 32,
                'weight_decay': 0.001,
                'scaler_type': 'standard'
            },
            '电导率': {
                'sequence_length': 14,
                'hidden_size': 96,
                'num_layers': 3,
                'dropout': 0.1,
                'learning_rate': 0.002,
                'batch_size': 8,
                'weight_decay': 0.001,
                'scaler_type': 'standard'
            }
        }
        
        # 加载配置
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                self.configs = json.load(f)
        else:
            self.configs = self.default_configs
        
        # 历史数据缓存
        self.history_cache = {}
        
        self._load_models()
    
    def _load_models(self):
        """加载预训练模型"""
        print("加载水质预测模型...")
        
        for target in self.target_columns:
            try:
                # 加载模型
                model_path = os.path.join(self.model_dir, f"nas_{target}_model.pth")
                if os.path.exists(model_path):
                    # 加载完整状态字典
                    checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
                    
                    # 从checkpoint中获取模型配置
                    model_config = checkpoint.get('config', {})
                    sequence_length = model_config.get('sequence_length', 14)
                    hidden_size = model_config.get('hidden_size', 128)
                    num_layers = model_config.get('num_layers', 1)
                    dropout = model_config.get('dropout', 0.5)
                    
                    # 创建模型（输入维度需要从checkpoint中获取）
                    lstm_weight_shape = checkpoint['model_state_dict']['lstm.weight_ih_l0'].shape
                    input_size = lstm_weight_shape[1]  # 从权重形状获取输入维度
                    
                    model = SimpleLSTMModel(input_size, hidden_size, num_layers, dropout)
                    model.load_state_dict(checkpoint['model_state_dict'])
                    model.to(self.device)
                    model.eval()
                    self.models[target] = {
                        'model': model,
                        'sequence_length': sequence_length,
                        'input_size': input_size,
                        'feature_scaler': checkpoint.get('feature_scaler'),
                        'target_scaler': checkpoint.get('target_scaler')
                    }
                    
                    print(f"✅ 加载 {target} 模型成功 (输入维度: {input_size}, 序列长度: {sequence_length})")
                else:
                    print(f"❌ 未找到 {target} 模型文件: {model_path}")
                    
            except Exception as e:
                print(f"❌ 加载 {target} 模型失败: {str(e)}")
    
    def create_smart_forward_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """创建智能前序特征 - 基于forward_nas_solution.py"""
        print("创建智能前序特征...")
        
        # 确保数据是DataFrame
        if isinstance(data, dict):
            df_features = pd.DataFrame([data])
        else:
            df_features = data.copy()
        
        # 添加时间戳
        if 'timestamp' in df_features.columns:
            df_features['时间戳'] = pd.to_datetime(df_features['timestamp'])
        else:
            df_features['时间戳'] = pd.Timestamp.now()
        
        # 1. 基础时间特征
        df_features['小时'] = df_features['时间戳'].dt.hour
        df_features['星期'] = df_features['时间戳'].dt.dayofweek
        df_features['是否工作日'] = (df_features['星期'] < 5).astype(int)
        
        # 2. 目标数据特征工程
        for col in self.target_columns:
            if col not in df_features.columns:
                continue
            
            # 异常值处理
            Q1, Q3 = df_features[col].quantile([0.25, 0.75])
            IQR = Q3 - Q1
            outliers = (df_features[col] < Q1 - 2*IQR) | (df_features[col] > Q3 + 2*IQR)
            df_features[f'{col}_is_outlier'] = outliers.astype(int)
            
            # 数据平滑
            df_features[f'{col}_smooth3'] = df_features[col].rolling(3, center=True).mean()
            df_features[f'{col}_smooth7'] = df_features[col].rolling(7, center=True).mean()
            
            # 滞后特征
            if col == '电导率':
                for lag in [1, 2, 3, 7, 14]:
                    df_features[f'{col}_lag{lag}'] = df_features[col].shift(lag)
            elif col == 'COD':
                for lag in [1, 2, 3, 7]:
                    df_features[f'{col}_lag{lag}'] = df_features[col].shift(lag)
            else:
                for lag in [1, 2, 3]:
                    df_features[f'{col}_lag{lag}'] = df_features[col].shift(lag)
            
            # 差分特征
            df_features[f'{col}_diff1'] = df_features[col].diff(1)
            df_features[f'{col}_pct_change'] = df_features[col].pct_change(1)
            
            # 移动统计特征
            for window in [3, 7]:
                df_features[f'{col}_mean{window}'] = df_features[col].rolling(window).mean()
                df_features[f'{col}_std{window}'] = df_features[col].rolling(window).std()
                df_features[f'{col}_min{window}'] = df_features[col].rolling(window).min()
                df_features[f'{col}_max{window}'] = df_features[col].rolling(window).max()
            
            # 趋势特征
            df_features[f'{col}_trend3'] = df_features[col].rolling(3).apply(
                lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) == 3 else 0, raw=False
            )
        
        # 3. 智能前序特征
        # 强相关前序特征
        if 'COD1' in df_features.columns and '电导率' in df_features.columns:
            df_features['COD1_电导率_ratio'] = df_features['COD1'] / (df_features['电导率'] + 1e-6)
            df_features['COD1_电导率_diff'] = df_features['COD1'] - df_features['电导率']
        
        if 'NTU2' in df_features.columns and 'COD' in df_features.columns:
            df_features['NTU2_COD_ratio'] = df_features['NTU2'] / (df_features['COD'] + 1e-6)
            df_features['NTU2_COD_prod'] = df_features['NTU2'] * df_features['COD']
        
        # 处理效率特征
        if 'COD1' in df_features.columns and 'COD' in df_features.columns:
            df_features['COD_removal_rate'] = (df_features['COD1'] - df_features['COD']) / (df_features['COD1'] + 1e-6) * 100
            df_features['COD_removal_efficiency'] = df_features['COD_removal_rate'].rolling(7).mean()
        
        if 'NTU1' in df_features.columns and 'NTU' in df_features.columns:
            df_features['NTU_removal_rate'] = (df_features['NTU1'] - df_features['NTU']) / (df_features['NTU1'] + 1e-6) * 100
            df_features['NTU_removal_efficiency'] = df_features['NTU_removal_rate'].rolling(7).mean()
        
        if 'PH1' in df_features.columns and 'PH' in df_features.columns:
            df_features['PH_change'] = df_features['PH'] - df_features['PH1']
            df_features['PH_change_abs'] = np.abs(df_features['PH_change'])
        
        # 重要的前序数据滞后特征
        if 'NTU2' in df_features.columns:
            df_features['NTU2_lag1'] = df_features['NTU2'].shift(1)
        if 'COD2' in df_features.columns:
            df_features['COD2_lag1'] = df_features['COD2'].shift(1)
        if 'NTU11' in df_features.columns:
            df_features['NTU11_lag5'] = df_features['NTU11'].shift(5)
        if 'NTU6' in df_features.columns:
            df_features['NTU6_lag6'] = df_features['NTU6'].shift(6)
        if 'COD1' in df_features.columns:
            df_features['COD1_lag3'] = df_features['COD1'].shift(3)
        
        # 阶段性处理特征
        stage1_cols = ['PH1', 'COD1', 'NTU1']
        if all(col in df_features.columns for col in stage1_cols):
            df_features['stage1_avg'] = df_features[stage1_cols].mean(axis=1)
        
        stage2_cols = ['PH2', 'NTU2', 'COD2']
        if all(col in df_features.columns for col in stage2_cols):
            df_features['stage2_avg'] = df_features[stage2_cols].mean(axis=1)
        
        # 交叉特征
        if 'COD1' in df_features.columns and 'NTU2' in df_features.columns:
            df_features['COD1_NTU2_ratio'] = df_features['COD1'] / (df_features['NTU2'] + 1e-6)
        
        # 周期性特征
        for col in self.target_columns:
            if col in df_features.columns:
                df_features[f'{col}_hour_sin'] = np.sin(2 * np.pi * df_features['小时'] / 24)
                df_features[f'{col}_hour_cos'] = np.cos(2 * np.pi * df_features['小时'] / 24)
        
        # 处理NaN值
        numeric_cols = df_features.select_dtypes(include=[np.number]).columns
        df_features[numeric_cols] = df_features[numeric_cols].ffill().bfill()
        
        # 对于单条数据，先填充NaN再考虑是否dropna
        df_features = df_features.fillna(0).reset_index(drop=True)
        
        # 只有在数据行数大于1时才dropna，避免删除所有数据
        if len(df_features) > 1:
            df_features = df_features.dropna().reset_index(drop=True)
        
        print(f"智能前序特征后数据形状: {df_features.shape}")
        return df_features
    
    def create_sequences(self, features, targets, target_col_idx, seq_len):
        """创建时序序列"""
        X, y = [], []
        for i in range(seq_len, len(features)):
            X.append(features[i-seq_len:i])
            y.append(targets[i, target_col_idx])
        return np.array(X), np.array(y)
    
    def predict_single(self, data: pd.DataFrame, target: str) -> Dict:
        """单条数据预测 - 使用历史数据缓存"""
        if target not in self.models:
            return {"error": f"模型 {target} 未加载"}
        
        try:
            model_info = self.models[target]
            sequence_length = model_info['sequence_length']
            
            # 对当前数据进行特征工程
            current_features = self.create_smart_forward_features(data)
            if len(current_features) == 0:
                return {"error": "无法创建特征"}
            
            # 初始化目标的历史缓存
            if target not in self.history_cache:
                self.history_cache[target] = []
            
            # 将当前特征数据添加到缓存（取最后一行，因为这是最新的）
            current_row = current_features.iloc[-1:].copy()
            self.history_cache[target].append(current_row)
            
            # 保持缓存大小不超过需要的序列长度+1
            if len(self.history_cache[target]) > sequence_length + 1:
                self.history_cache[target] = self.history_cache[target][-(sequence_length + 1):]
            
            # 检查是否有足够的历史数据
            if len(self.history_cache[target]) < sequence_length:
                return {"error": f"需要至少 {sequence_length} 条历史数据，当前只有 {len(self.history_cache[target])} 条"}
            
            # 合并历史数据
            df_historical = pd.concat(self.history_cache[target], ignore_index=True)
            
            # 准备特征和目标
            feature_cols = [col for col in df_historical.columns if col not in ['时间戳', 'timestamp'] + self.target_columns]
            features = df_historical[feature_cols].values
            targets = df_historical[self.target_columns].values
            
            # 获取模型信息
            model = model_info['model']
            target_idx = self.target_columns.index(target)
            
            # 创建序列
            X, y = self.create_sequences(features, targets, target_idx, sequence_length)
            if len(X) == 0:
                return {"error": "数据不足，无法创建序列"}
            
            # 标准化 - 使用特征标准化器
            feature_scaler = model_info.get('feature_scaler')
            if feature_scaler is not None:
                n_samples, n_timesteps, n_features = X.shape
                X_reshaped = X.reshape(-1, n_features)
                X_scaled_reshaped = feature_scaler.transform(X_reshaped)
                X_scaled = X_scaled_reshaped.reshape(n_samples, n_timesteps, n_features)
            else:
                X_scaled = X
            
            # 转换为张量
            X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)
            
            # 预测
            with torch.no_grad():
                prediction, _ = model(X_tensor)
                prediction_value = prediction.cpu().numpy()[0][0]
            
            # 反标准化
            target_scaler = model_info.get('target_scaler')
            if target_scaler is not None:
                prediction_original = target_scaler.inverse_transform([[prediction_value]])[0][0]
            else:
                prediction_original = prediction_value
            
            return {
                "predicted_value": float(prediction_original),
                "confidence": 0.8,  # 简单置信度
                "model_loaded": True,
                "feature_count": len(feature_cols)
            }
            
        except Exception as e:
            return {"error": f"预测失败: {str(e)}"}
    
    def predict_batch(self, data: pd.DataFrame) -> Dict:
        """批量预测所有目标"""
        results = {}
        
        for target in self.target_columns:
            if target in self.models:
                result = self.predict_single(data, target)
                results[target] = result
            else:
                results[target] = {"error": f"模型 {target} 未加载"}
        
        return results
    
    def is_model_loaded(self, target: str) -> bool:
        """检查模型是否已加载"""
        return target in self.models