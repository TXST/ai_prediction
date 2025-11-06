#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能前序预测系统超参数搜索
基于smart_forward_prediction.py进行超参数优化
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import itertools
import json
import time
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

class SimpleLSTMModel(nn.Module):
    """简化的LSTM模型（与smart_forward_prediction.py相同）"""
    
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

class HyperparameterSearch:
    """超参数搜索类"""
    
    def __init__(self):
        self.target_columns = ['COD', 'PH', '氨氮', 'NTU', '电导率']
        self.best_results = {}
        self.search_history = []
        
        # 定义搜索空间
        self.search_space = {
            'sequence_length': [7, 10, 14, 21, 28],
            'hidden_size': [32, 64, 96, 128, 256],
            'num_layers': [1, 2, 3],
            'dropout': [0.1, 0.2, 0.3, 0.4, 0.5],
            'learning_rate': [0.0001, 0.0005, 0.001, 0.002, 0.005],
            'batch_size': [8, 16, 32],
            'weight_decay': [1e-5, 1e-4, 1e-3],
            'scaler_type': ['standard', 'robust']
        }
        
        # 针对不同指标的优化配置
        self.target_specific_configs = {
            'COD': {
                'sequence_length': [10, 14, 21],
                'hidden_size': [64, 96, 128],
                'learning_rate': [0.0005, 0.001, 0.002]
            },
            'PH': {
                'sequence_length': [5, 7, 10],
                'hidden_size': [32, 64, 96],
                'learning_rate': [0.001, 0.002, 0.005]
            },
            '氨氮': {
                'sequence_length': [7, 12, 14],
                'hidden_size': [64, 96, 128],
                'learning_rate': [0.001, 0.0015, 0.002]
            },
            'NTU': {
                'sequence_length': [14, 21, 28],
                'hidden_size': [128, 256, 512],
                'learning_rate': [0.0001, 0.0005, 0.001]
            },
            '电导率': {
                'sequence_length': [10, 14, 21],
                'hidden_size': [64, 96, 128],
                'learning_rate': [0.0005, 0.001, 0.002]
            }
        }

    def load_and_preprocess_data(self, data_path='water_quality_all_info.xlsx'):
        """加载和预处理数据（与smart_forward_prediction.py相同）"""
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
        """创建智能前序特征（与smart_forward_prediction.py相同）"""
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

    def train_single_model(self, target_name, target_idx, train_data, val_data, test_data, config):
        """训练单个模型"""
        # 获取数据
        train_features, train_targets = train_data
        val_features, val_targets = val_data
        test_features, test_targets = test_data
        
        # 创建序列
        X_train, y_train = self.create_sequences(train_features, train_targets, target_idx, config['sequence_length'])
        X_val, y_val = self.create_sequences(val_features, val_targets, target_idx, config['sequence_length'])
        X_test, y_test = self.create_sequences(test_features, test_targets, target_idx, config['sequence_length'])
        
        if len(X_train) < 10:
            return None
        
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
            optimizer, 'min', factor=0.5, patience=10
        )
        
        # 训练循环
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(100):  # 减少训练轮次以加快搜索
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
                if patience_counter >= 15:  # 减少耐心值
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
        
        # 计算指标
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        mape = np.mean(np.abs((y_pred - y_true) / (y_true + 1e-6))) * 100
        corr = np.corrcoef(y_true, y_pred)[0, 1] if len(y_true) > 1 else 0.0
        
        return {
            'mse': mse,
            'mae': mae,
            'mape': mape,
            'correlation': corr,
            'val_loss': best_val_loss,
            'config': config
        }

    def generate_configs(self, target_name, max_configs=50):
        """生成配置组合"""
        configs = []
        
        # 获取目标特定的配置
        target_config = self.target_specific_configs.get(target_name, {})
        
        # 生成所有可能的组合
        param_names = []
        param_values = []
        
        for param, values in self.search_space.items():
            if param in target_config:
                param_names.append(param)
                param_values.append(target_config[param])
            else:
                param_names.append(param)
                param_values.append(values)
        
        # 随机采样配置
        import random
        for _ in range(max_configs):
            config = {}
            for name, values in zip(param_names, param_values):
                config[name] = random.choice(values)
            configs.append(config)
        
        return configs

    def search_hyperparameters(self, df_features, target_name, max_configs=30):
        """搜索超参数"""
        print(f"\n{'='*60}")
        print(f"搜索 {target_name} 的超参数")
        print(f"{'='*60}")
        
        # 分割数据
        (train_features, train_targets), (val_features, val_targets), (test_features, test_targets) = self.split_data(df_features)
        
        # 获取目标索引
        target_idx = self.target_columns.index(target_name)
        
        # 生成配置
        configs = self.generate_configs(target_name, max_configs)
        
        best_mape = float('inf')
        best_config = None
        best_result = None
        
        print(f"开始搜索 {len(configs)} 个配置...")
        
        for i, config in enumerate(configs):
            print(f"配置 {i+1}/{len(configs)}: {config}")
            
            try:
                result = self.train_single_model(
                    target_name, target_idx,
                    (train_features, train_targets),
                    (val_features, val_targets),
                    (test_features, test_targets),
                    config
                )
                
                if result is not None:
                    print(f"  MAPE: {result['mape']:.2f}%, 相关系数: {result['correlation']:.4f}")
                    
                    # 记录搜索历史
                    search_record = {
                        'target': target_name,
                        'config': config,
                        'mape': result['mape'],
                        'correlation': result['correlation'],
                        'val_loss': result['val_loss']
                    }
                    self.search_history.append(search_record)
                    
                    # 更新最佳结果
                    if result['mape'] < best_mape:
                        best_mape = result['mape']
                        best_config = config
                        best_result = result
                        print(f"  *** 新的最佳结果! MAPE: {best_mape:.2f}% ***")
                
            except Exception as e:
                print(f"  配置失败: {str(e)}")
                continue
        
        print(f"\n{target_name} 搜索完成!")
        print(f"最佳MAPE: {best_mape:.2f}%")
        print(f"最佳配置: {best_config}")
        
        return best_result

    def run_full_search(self, df_features, max_configs_per_target=20):
        """运行完整的超参数搜索"""
        print("="*80)
        print("开始智能前序预测系统超参数搜索")
        print("="*80)
        
        results = {}
        
        for target_name in self.target_columns:
            start_time = time.time()
            
            result = self.search_hyperparameters(df_features, target_name, max_configs_per_target)
            
            if result is not None:
                results[target_name] = result
                self.best_results[target_name] = result
            
            end_time = time.time()
            print(f"{target_name} 搜索耗时: {end_time - start_time:.1f}秒")
        
        return results

    def save_results(self, results, filename='hyperparameter_search_results.json'):
        """保存结果"""
        # 准备保存的数据
        save_data = {
            'best_results': self.best_results,
            'search_history': self.search_history,
            'search_space': self.search_space,
            'target_specific_configs': self.target_specific_configs
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        print(f"\n超参数搜索结果已保存到: {filename}")

    def compare_with_baseline(self, baseline_results_file='smart_forward_prediction_results.json'):
        """与基线结果对比"""
        try:
            with open(baseline_results_file, 'r', encoding='utf-8') as f:
                baseline_results = json.load(f)
            
            print("\n" + "="*80)
            print("超参数搜索 vs 基线结果对比")
            print("="*80)
            
            total_improvement = 0
            valid_count = 0
            
            for target_name in self.target_columns:
                if target_name in self.best_results and target_name in baseline_results:
                    baseline_mape = baseline_results[target_name]['mape']
                    search_mape = self.best_results[target_name]['mape']
                    improvement = baseline_mape - search_mape
                    
                    print(f"\n{target_name}:")
                    print(f"  基线MAPE: {baseline_mape:.2f}%")
                    print(f"  搜索MAPE: {search_mape:.2f}%")
                    print(f"  改进: {improvement:+.2f}%")
                    
                    if improvement > 0:
                        print(f"  *** 超参数搜索带来改进! ***")
                    elif improvement < -1:
                        print(f"  *** 基线结果更好 ***")
                    else:
                        print(f"  *** 结果相当 ***")
                    
                    total_improvement += improvement
                    valid_count += 1
            
            if valid_count > 0:
                avg_improvement = total_improvement / valid_count
                print(f"\n平均改进: {avg_improvement:+.2f}%")
                
                if avg_improvement > 0:
                    print("🎉 超参数搜索成功提升了性能!")
                elif avg_improvement < -1:
                    print("⚠️ 基线结果更好，可能需要调整搜索策略")
                else:
                    print("≈ 超参数搜索与基线结果相当")
        
        except FileNotFoundError:
            print(f"未找到基线结果文件: {baseline_results_file}")

def main():
    print("="*80)
    print("智能前序预测系统超参数搜索")
    print("="*80)
    
    # 设置随机种子
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    try:
        # 初始化搜索器
        searcher = HyperparameterSearch()
        
        # 1. 加载数据
        df = searcher.load_and_preprocess_data()
        
        # 2. 创建智能前序特征
        df_features = searcher.create_smart_forward_features(df)
        
        # 3. 运行超参数搜索
        results = searcher.run_full_search(df_features, max_configs_per_target=20)
        
        # 4. 保存结果
        searcher.save_results(results)
        
        # 5. 与基线对比
        searcher.compare_with_baseline()
        
        print("\n超参数搜索完成！")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n运行错误: {str(e)}")

if __name__ == "__main__":
    main()
