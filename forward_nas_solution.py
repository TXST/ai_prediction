#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
前序数据NAS解决方案
基于超参数搜索的最佳配置重写smart_forward_prediction.py
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import os
import json
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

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

class ForwardNASPredictor:
    """前序数据NAS预测系统"""
    
    def __init__(self, config_file='model_configs.json'):
        self.target_columns = ['COD', 'PH', '氨氮', 'NTU', '电导率']
        self.models = {}
        self.scalers = {}
        
        # 加载配置
        self.load_configs(config_file)
        
        print("配置加载完成:")
        print(f"  使用优化配置: {self.use_optimized}")
        print(f"  目标指标: {self.target_columns}")

    def load_configs(self, config_file):
        """加载配置文件"""
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                configs = json.load(f)
            
            self.baseline_configs = configs['baseline_configs']
            self.optimized_configs = configs['optimized_configs']
            self.common_params = configs['common_params']
            
            # 默认使用优化配置
            self.use_optimized = True
            self.model_configs = self.optimized_configs
            
        except FileNotFoundError:
            print(f"配置文件 {config_file} 不存在，使用默认配置")
            self._create_default_configs()

    def _create_default_configs(self):
        """创建默认配置"""
        self.model_configs = {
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


    def load_and_preprocess_data(self, data_path='water_quality_all_info.xlsx'):
        """加载和预处理数据"""
        print("加载数据...")
        df = pd.read_excel(data_path, sheet_name='Sheet1')
        df['时间戳'] = pd.to_datetime(df['时间戳'])
        df = df.sort_values('时间戳').reset_index(drop=True)
        
        # 数据清洗
        df = df.replace('无', np.nan)
        for col in df.columns:
            if col != '时间戳':
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace(r'\.{1,}', '.', regex=True),
                    errors='coerce'
                )
        df = df.ffill()
        
        print(f"原始数据形状: {df.shape}")
        return df

    def create_smart_forward_features(self, df):
        """创建智能前序特征"""
        print("创建智能前序特征...")
        df_features = df.copy()
        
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

    def split_data(self, df_features):
        """分割数据"""
        feature_cols = [col for col in df_features.columns if col not in ['时间戳'] + self.target_columns]
        features = df_features[feature_cols].values
        targets = df_features[self.target_columns].values
        
        # 时间分割
        train_size = int(0.6 * len(features))
        val_size = int(0.2 * len(features))
        
        train_features = features[:train_size]
        train_targets = targets[:train_size]
        val_features = features[train_size:train_size + val_size]
        val_targets = targets[train_size:train_size + val_size]
        test_features = features[train_size + val_size:]
        test_targets = targets[train_size + val_size:]
        
        return (train_features, train_targets), (val_features, val_targets), (test_features, test_targets)

    def calculate_trend_accuracy(self, y_true, y_pred, threshold=0.01):
        """计算趋势准确率"""
        # 计算真实趋势
        true_trend = np.diff(y_true)
        true_trend_labels = np.where(true_trend > threshold, 1, np.where(true_trend < -threshold, -1, 0))
        
        # 计算预测趋势
        pred_trend = np.diff(y_pred)
        pred_trend_labels = np.where(pred_trend > threshold, 1, np.where(pred_trend < -threshold, -1, 0))
        
        # 计算准确率
        trend_accuracy = np.mean(true_trend_labels == pred_trend_labels)
        return trend_accuracy

    def train_single_model(self, target_name, target_idx, train_data, val_data, test_data):
        """训练单个模型"""
        print(f"\n{'='*50}")
        print(f"训练 {target_name} NAS模型")
        print(f"{'='*50}")
        
        config = self.model_configs[target_name]
        
        # 获取数据
        train_features, train_targets = train_data
        val_features, val_targets = val_data
        test_features, test_targets = test_data
        
        # 创建序列
        X_train, y_train = self.create_sequences(train_features, train_targets, target_idx, config['sequence_length'])
        X_val, y_val = self.create_sequences(val_features, val_targets, target_idx, config['sequence_length'])
        X_test, y_test = self.create_sequences(test_features, test_targets, target_idx, config['sequence_length'])
        
        if len(X_train) < 10:
            print(f"训练数据不足，跳过 {target_name}")
            return None
        
        print(f"训练序列形状: {X_train.shape}")
        print(f"验证序列形状: {X_val.shape}")
        print(f"测试序列形状: {X_test.shape}")
        
        # 数据标准化
        if config['scaler_type'] == 'robust':
            feature_scaler = RobustScaler()
        else:
            feature_scaler = StandardScaler()
        
        # 特征标准化
        n_samples, n_timesteps, n_features = X_train.shape
        X_train_reshaped = X_train.reshape(-1, n_features)
        X_train_scaled_reshaped = feature_scaler.fit_transform(X_train_reshaped)
        X_train_scaled = X_train_scaled_reshaped.reshape(n_samples, n_timesteps, n_features)
        
        X_val_reshaped = X_val.reshape(-1, n_features)
        X_val_scaled_reshaped = feature_scaler.transform(X_val_reshaped)
        X_val_scaled = X_val_scaled_reshaped.reshape(X_val.shape[0], n_timesteps, n_features)
        
        X_test_reshaped = X_test.reshape(-1, n_features)
        X_test_scaled_reshaped = feature_scaler.transform(X_test_reshaped)
        X_test_scaled = X_test_scaled_reshaped.reshape(X_test.shape[0], n_timesteps, n_features)
        
        # 目标标准化
        target_scaler = StandardScaler()
        y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
        y_val_scaled = target_scaler.transform(y_val.reshape(-1, 1)).flatten()
        y_test_scaled = target_scaler.transform(y_test.reshape(-1, 1)).flatten()
        
        # 保存标准化器
        self.scalers[f'{target_name}_feature'] = feature_scaler
        self.scalers[f'{target_name}_target'] = target_scaler
        
        # 数据加载器
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train_scaled).to(device),
            torch.FloatTensor(y_train_scaled).to(device)
        )
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
        
        val_dataset = TensorDataset(
            torch.FloatTensor(X_val_scaled).to(device),
            torch.FloatTensor(y_val_scaled).to(device)
        )
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)
        
        # 模型初始化
        model = SimpleLSTMModel(
            input_size=n_features,
            hidden_size=config['hidden_size'],
            num_layers=config['num_layers'],
            dropout=config['dropout']
        ).to(device)
        
        # 优化器和损失函数
        optimizer = optim.Adam(
            model.parameters(), 
            lr=config['learning_rate'], 
            weight_decay=config['weight_decay']
        )
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 'min', factor=0.5, patience=15
        )
        
        # 训练循环
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(200):
            # 训练
            model.train()
            train_loss = 0.0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs, _ = model(batch_X)
                loss = criterion(outputs.squeeze(), batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()
            
            # 验证
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    outputs, _ = model(batch_X)
                    val_loss += criterion(outputs.squeeze(), batch_y).item()
            
            avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else float('inf')
            scheduler.step(avg_val_loss)
            
            # 早停
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model_state = model.state_dict()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= 30:
                    print(f"早停于Epoch {epoch+1}，最佳验证损失: {best_val_loss:.6f}")
                    break
        
        # 加载最佳模型
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        # 测试
        model.eval()
        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
            y_pred_scaled, _ = model(X_test_tensor)
            y_pred = target_scaler.inverse_transform(y_pred_scaled.cpu().numpy()).flatten()
        
        y_true = y_test.flatten()
        
        # 计算详细指标
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        mape = np.mean(np.abs((y_pred - y_true) / (y_true + 1e-6))) * 100
        corr = np.corrcoef(y_true, y_pred)[0, 1] if len(y_true) > 1 else 0.0
        trend_accuracy = self.calculate_trend_accuracy(y_true, y_pred)
        
        # 计算预测范围和真实范围
        pred_range = [float(np.min(y_pred)), float(np.max(y_pred))]
        true_range = [float(np.min(y_true)), float(np.max(y_true))]
        
        print(f"测试结果:")
        print(f"  MSE: {mse:.6f}")
        print(f"  MAE: {mae:.6f}")
        print(f"  MAPE: {mape:.2f}%")
        print(f"  相关系数: {corr:.4f}")
        print(f"  趋势准确率: {trend_accuracy:.4f}")
        print(f"  预测范围: [{pred_range[0]:.4f}, {pred_range[1]:.4f}]")
        print(f"  真实范围: [{true_range[0]:.4f}, {true_range[1]:.4f}]")
        
        # 保存模型
        self.models[target_name] = model
        
        # 保存模型到文件
        os.makedirs('models', exist_ok=True)
        model_path = f'models/nas_{target_name}_model.pth'
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': config,
            'feature_scaler': feature_scaler,
            'target_scaler': target_scaler
        }, model_path)
        print(f"  模型已保存到: {model_path}")
        
        return {
            'mse': mse,
            'mae': mae,
            'mape': mape,
            'correlation': corr,
            'trend_accuracy': trend_accuracy,
            'pred_range': pred_range,
            'true_range': true_range,
            'predictions': y_pred.tolist(),
            'actuals': y_true.tolist(),
            'config': config,
            'model_path': model_path
        }

    def train_and_evaluate(self, df_features):
        """训练和评估所有模型"""
        print("\n" + "="*60)
        print("开始训练前序数据NAS预测系统")
        print(f"使用配置: {'优化配置' if self.use_optimized else '基线配置'}")
        print("="*60)
        
        # 分割数据
        (train_features, train_targets), (val_features, val_targets), (test_features, test_targets) = self.split_data(df_features)
        
        print(f"训练集: {train_features.shape}")
        print(f"验证集: {val_features.shape}")
        print(f"测试集: {test_features.shape}")
        
        # 训练每个指标的模型
        results = {}
        for i, target_name in enumerate(self.target_columns):
            result = self.train_single_model(
                target_name, i, 
                (train_features, train_targets),
                (val_features, val_targets),
                (test_features, test_targets)
            )
            if result is not None:
                results[target_name] = result
        
        return results

    def save_results(self, results, filename='forward_nas_results.json'):
        """保存结果"""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到: {filename}")

    def load_model(self, target_name, model_path):
        """加载保存的模型"""
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)
            
            # 重建模型
            config = checkpoint['config']
            model = SimpleLSTMModel(
                input_size=136,  # 特征数量
                hidden_size=config['hidden_size'],
                num_layers=config['num_layers'],
                dropout=config['dropout']
            ).to(device)
            
            # 加载权重
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            
            # 加载标准化器
            feature_scaler = checkpoint['feature_scaler']
            target_scaler = checkpoint['target_scaler']
            
            return model, feature_scaler, target_scaler, config
        else:
            print(f"模型文件不存在: {model_path}")
            return None, None, None, None

def main():
    print("="*80)
    print("前序数据NAS预测系统")
    print("基于超参数搜索的最佳配置")
    print("="*80)
    
    # 设置随机种子
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    try:
        # 初始化预测器
        predictor = ForwardNASPredictor()
        
        # 1. 加载数据
        df = predictor.load_and_preprocess_data()
        
        # 2. 创建智能前序特征
        df_features = predictor.create_smart_forward_features(df)
        
        # 3. 训练和评估（使用优化配置）
        results = predictor.train_and_evaluate(df_features)
        
        # 4. 保存结果
        predictor.save_results(results)
        
        # 5. 打印总结
        print("\n" + "="*80)
        print("前序数据NAS预测结果总结")
        print("="*80)
        
        total_mape = 0
        total_trend_acc = 0
        valid_count = 0
        
        for target_name, result in results.items():
            print(f"\n{target_name}:")
            print(f"  MAPE: {result['mape']:.2f}%")
            print(f"  相关系数: {result['correlation']:.4f}")
            print(f"  趋势准确率: {result['trend_accuracy']:.4f}")
            print(f"  预测范围: [{result['pred_range'][0]:.4f}, {result['pred_range'][1]:.4f}]")
            print(f"  真实范围: [{result['true_range'][0]:.4f}, {result['true_range'][1]:.4f}]")
            
            total_mape += result['mape']
            total_trend_acc += result['trend_accuracy']
            valid_count += 1
        
        if valid_count > 0:
            print(f"\n整体平均:")
            print(f"  MAPE: {total_mape/valid_count:.2f}%")
            print(f"  趋势准确率: {total_trend_acc/valid_count:.4f}")
        
        print("\n前序数据NAS预测系统运行完成！")
        print("\n所有模型已保存到 models/ 目录下")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n运行错误: {str(e)}")

if __name__ == "__main__":
    main()
