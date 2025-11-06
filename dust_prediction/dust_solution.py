#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
粉尘预测解决方案 - 支持三种配置
1. optimized - 优化配置
2. hyperparameter_search - 超参数搜索配置  
3. enhanced_search - 增强搜索配置
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet, HuberRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.feature_selection import SelectFromModel
import xgboost as xgb
import lightgbm as lgb
import json
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

class DustLSTM(nn.Module):
    """粉尘LSTM模型"""
    
    def __init__(self, input_size, hidden_size=16, num_layers=1, dropout=0.2):
        super(DustLSTM, self).__init__()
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
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x, hidden=None):
        if hidden is None:
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            hidden = (h0, c0)
        
        lstm_out, hidden = self.lstm(x, hidden)
        out = self.fc(lstm_out[:, -1, :])
        return out, hidden

class DustPredictor:
    """粉尘预测器 - 支持三种配置"""
    
    def __init__(self, config_path='dust_model_configs.json'):
        self.config_path = config_path
        self.configs = self.load_configs()
        self.target_columns = self.configs['common_params']['target_columns']
        self.feature_columns = self.configs['common_params']['feature_columns']
        self.models = {}
        self.scalers = {}
        self.feature_scalers = {}
        
    def load_configs(self):
        """加载配置文件"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"配置文件 {self.config_path} 不存在")
            return None

    def load_and_preprocess_data(self, data_path='../dust.xls'):
        """加载和预处理数据"""
        print("加载粉尘数据...")
        df = pd.read_excel(data_path)
        df['数据时间'] = pd.to_datetime(df['数据时间'])
        df = df.sort_values('数据时间').reset_index(drop=True)
        
        # 数据清洗
        df = df.replace('无', np.nan)
        for col in df.columns:
            if col not in ['数据时间', '站点名称', '设备SN']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df = df.ffill()
        print(f"数据形状: {df.shape}")
        return df

    def robust_data_preprocessing(self, df, site_name):
        """稳健数据预处理"""
        print(f"为站点 {site_name} 进行稳健数据预处理...")
        
        site_data = df[df['站点名称'] == site_name].copy()
        
        # 1. 异常值处理
        for col in self.target_columns:
            if col in site_data.columns:
                Q1 = site_data[col].quantile(0.25)
                Q3 = site_data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                site_data[col] = site_data[col].clip(lower=lower_bound, upper=upper_bound)
        
        # 2. 数据平滑
        for col in self.target_columns:
            if col in site_data.columns:
                site_data[col] = site_data[col].rolling(window=3, center=True, min_periods=1).mean()
        
        # 3. 对数变换
        for col in self.target_columns:
            if col in site_data.columns:
                site_data[col] = site_data[col] + 1e-6
                site_data[f'{col}_log'] = np.log(site_data[col])
        
        # 4. 差分变换
        for col in self.target_columns:
            if col in site_data.columns:
                site_data[f'{col}_diff'] = site_data[col].diff(1)
        
        # 5. 标准化
        for col in self.target_columns:
            if col in site_data.columns:
                scaler = RobustScaler()
                site_data[f'{col}_scaled'] = scaler.fit_transform(site_data[[col]])
        
        print(f"预处理后数据形状: {site_data.shape}")
        return site_data

    def create_smart_features(self, df, site_name):
        """创建智能特征"""
        print(f"为站点 {site_name} 创建智能特征...")
        
        site_data = df[df['站点名称'] == site_name].copy()
        df_features = site_data.copy()
        
        # 1. 基础时间特征
        df_features['小时'] = df_features['数据时间'].dt.hour
        df_features['星期'] = df_features['数据时间'].dt.dayofweek
        df_features['月份'] = df_features['数据时间'].dt.month
        df_features['是否工作日'] = (df_features['星期'] < 5).astype(int)
        
        # 2. 周期性特征
        df_features['小时_sin'] = np.sin(2 * np.pi * df_features['小时'] / 24)
        df_features['小时_cos'] = np.cos(2 * np.pi * df_features['小时'] / 24)
        df_features['星期_sin'] = np.sin(2 * np.pi * df_features['星期'] / 7)
        df_features['星期_cos'] = np.cos(2 * np.pi * df_features['星期'] / 7)
        
        # 3. 目标变量特征
        for col in self.target_columns:
            if col in df_features.columns:
                df_features[f'{col}_lag1'] = df_features[col].shift(1)
                df_features[f'{col}_lag2'] = df_features[col].shift(2)
                df_features[f'{col}_ma3'] = df_features[col].rolling(3, min_periods=1).mean()
                df_features[f'{col}_pct_change'] = df_features[col].pct_change(1)
                df_features[f'{col}_pct_change'] = df_features[f'{col}_pct_change'].replace([np.inf, -np.inf], 0)
        
        # 4. 气象特征
        for col in self.feature_columns:
            if col in df_features.columns:
                df_features[f'{col}_lag1'] = df_features[col].shift(1)
                df_features[f'{col}_ma3'] = df_features[col].rolling(3, min_periods=1).mean()
        
        # 5. 交叉特征
        if 'PM2.5（ug/m3）' in df_features.columns and 'PM10（ug/m3）' in df_features.columns:
            pm10_safe = df_features['PM10（ug/m3）'] + 1e-6
            df_features['PM2.5_PM10_ratio'] = df_features['PM2.5（ug/m3）'] / pm10_safe
            df_features['PM2.5_PM10_ratio'] = df_features['PM2.5_PM10_ratio'].replace([np.inf, -np.inf], 1.0)
        
        if 'PM10（ug/m3）' in df_features.columns and 'TSP（ug/m3）' in df_features.columns:
            tsp_safe = df_features['TSP（ug/m3）'] + 1e-6
            df_features['PM10_TSP_ratio'] = df_features['PM10（ug/m3）'] / tsp_safe
            df_features['PM10_TSP_ratio'] = df_features['PM10_TSP_ratio'].replace([np.inf, -np.inf], 1.0)
        
        # 6. 气象组合特征
        if '风速（ m/s）' in df_features.columns and '风向（°）' in df_features.columns:
            wind_dir = df_features['风向（°）'].fillna(0)
            df_features['风速_风向_x'] = df_features['风速（ m/s）'] * np.cos(np.radians(wind_dir))
            df_features['风速_风向_y'] = df_features['风速（ m/s）'] * np.sin(np.radians(wind_dir))
        
        if '温度（℃）' in df_features.columns and '湿度（%RH）' in df_features.columns:
            humidity_safe = df_features['湿度（%RH）'] + 1e-6
            df_features['温湿度指数'] = df_features['温度（℃）'] * df_features['湿度（%RH）'] / 100
            df_features['温湿度比'] = df_features['温度（℃）'] / humidity_safe
            df_features['温湿度比'] = df_features['温湿度比'].replace([np.inf, -np.inf], 1.0)
        
        # 7. 处理NaN值
        numeric_cols = df_features.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df_features[col] = df_features[col].replace([np.inf, -np.inf], np.nan)
            df_features[col] = df_features[col].ffill()
            if df_features[col].isna().any():
                median_val = df_features[col].median()
                df_features[col] = df_features[col].fillna(median_val)
        
        df_features = df_features.dropna().reset_index(drop=True)
        
        print(f"智能特征后数据形状: {df_features.shape}")
        return df_features

    def select_features(self, X, y, feature_names, method='correlation'):
        """特征选择"""
        if method == 'correlation':
            # 基于相关性的特征选择
            corr_matrix = np.corrcoef(X.T)
            high_corr_pairs = []
            
            for i in range(len(corr_matrix)):
                for j in range(i+1, len(corr_matrix)):
                    if abs(corr_matrix[i, j]) > 0.8:  # 高相关性阈值
                        high_corr_pairs.append((i, j, corr_matrix[i, j]))
            
            # 删除高相关特征中的一个
            features_to_remove = set()
            for i, j, corr in high_corr_pairs:
                # 保留与目标变量相关性更高的特征
                corr_i = abs(np.corrcoef(X[:, i], y)[0, 1])
                corr_j = abs(np.corrcoef(X[:, j], y)[0, 1])
                
                if corr_i < corr_j:
                    features_to_remove.add(i)
                else:
                    features_to_remove.add(j)
            
            # 保留特征
            keep_indices = [i for i in range(X.shape[1]) if i not in features_to_remove]
            X_selected = X[:, keep_indices]
            selected_features = [feature_names[i] for i in keep_indices]
            
            return X_selected, selected_features
        
        return X, feature_names

    def create_sequences(self, features, targets, target_col_idx, seq_len):
        """创建时序序列"""
        X, y = [], []
        for i in range(seq_len, len(features)):
            X.append(features[i-seq_len:i])
            y.append(targets[i, target_col_idx])
        return np.array(X), np.array(y)

    def split_data_temporal(self, df_features, train_ratio=0.8):
        """时序数据分割"""
        feature_cols = [col for col in df_features.columns if col not in ['数据时间', '站点名称', '设备SN'] + self.target_columns]
        features = df_features[feature_cols].values
        targets = df_features[self.target_columns].values
        
        n_samples = len(features)
        train_size = int(n_samples * train_ratio)
        
        train_features = features[:train_size]
        train_targets = targets[:train_size]
        test_features = features[train_size:]
        test_targets = targets[train_size:]
        
        print(f"时序分割: 训练集 {len(train_features)} 样本, 测试集 {len(test_features)} 样本")
        return (train_features, train_targets), (test_features, test_targets), feature_cols

    def train_lstm_model(self, target_name, target_idx, train_data, test_data, feature_names, config):
        """训练LSTM模型"""
        print(f"\n训练 {target_name} LSTM模型...")
        
        train_features, train_targets = train_data
        test_features, test_targets = test_data
        
        # 创建序列
        X_train, y_train = self.create_sequences(train_features, train_targets, target_idx, config['sequence_length'])
        X_test, y_test = self.create_sequences(test_features, test_targets, target_idx, config['sequence_length'])
        
        if len(X_train) < 5:
            print(f"训练数据不足，跳过 {target_name}")
            return None
        
        print(f"训练序列形状: {X_train.shape}")
        print(f"测试序列形状: {X_test.shape}")
        
        # 数据标准化
        feature_scaler = RobustScaler()
        target_scaler = RobustScaler()
        
        n_samples, n_timesteps, n_features = X_train.shape
        X_train_reshaped = X_train.reshape(-1, n_features)
        X_train_scaled_reshaped = feature_scaler.fit_transform(X_train_reshaped)
        X_train_scaled = X_train_scaled_reshaped.reshape(n_samples, n_timesteps, n_features)
        
        X_test_reshaped = X_test.reshape(-1, n_features)
        X_test_scaled_reshaped = feature_scaler.transform(X_test_reshaped)
        X_test_scaled = X_test_scaled_reshaped.reshape(X_test.shape[0], n_timesteps, n_features)
        
        y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
        y_test_scaled = target_scaler.transform(y_test.reshape(-1, 1)).flatten()
        
        # 数据加载器
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train_scaled).to(device),
            torch.FloatTensor(y_train_scaled).to(device)
        )
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=False)
        
        # 模型初始化
        model = DustLSTM(
            input_size=n_features,
            hidden_size=config['hidden_size'],
            num_layers=config['num_layers'],
            dropout=config['dropout']
        ).to(device)
        
        # 优化器和损失函数
        optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.7, patience=5)
        
        # 使用验证集进行早停
        val_size = max(1, int(len(X_train_scaled) * 0.2))
        X_train_final = X_train_scaled[:-val_size]
        y_train_final = y_train_scaled[:-val_size]
        X_val = X_train_scaled[-val_size:]
        y_val = y_train_scaled[-val_size:]
        
        # 重新创建数据加载器
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train_final).to(device),
            torch.FloatTensor(y_train_final).to(device)
        )
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=False)
        
        # 训练循环
        best_val_loss = float('inf')
        patience = 0
        max_patience = config.get('patience', 15)
        
        for epoch in range(config['epochs']):
            model.train()
            train_loss = 0.0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs, _ = model(batch_X)
                loss = criterion(outputs.squeeze(), batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.get('clip_grad_norm', 1.0))
                optimizer.step()
                train_loss += loss.item()
            
            # 验证
            model.eval()
            with torch.no_grad():
                X_val_tensor = torch.FloatTensor(X_val).to(device)
                y_val_pred, _ = model(X_val_tensor)
                val_loss = criterion(y_val_pred.squeeze(), torch.FloatTensor(y_val).to(device))
            
            avg_train_loss = train_loss / len(train_loader)
            scheduler.step(val_loss.item())
            
            if val_loss.item() < best_val_loss:
                best_val_loss = val_loss.item()
                best_model_state = model.state_dict()
                patience = 0
            else:
                patience += 1
                if patience >= max_patience:
                    print(f"早停于Epoch {epoch+1}")
                    break
        
        # 加载最佳模型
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
        r2 = r2_score(y_true, y_pred)
        
        print(f"LSTM结果: MSE={mse:.4f}, MAE={mae:.4f}, MAPE={mape:.2f}%, 相关系数={corr:.4f}, R²={r2:.4f}")
        
        # 保存模型和缩放器
        self.models[target_name] = {
            'model': model,
            'type': 'LSTM',
            'config': config
        }
        self.scalers[target_name] = target_scaler
        self.feature_scalers[target_name] = feature_scaler
        
        return {
            'model_type': 'LSTM',
            'mse': mse,
            'mae': mae,
            'mape': mape,
            'correlation': corr,
            'r2': r2,
            'predictions': y_pred.tolist(),
            'actuals': y_true.tolist()
        }

    def train_ml_models(self, target_name, target_idx, train_data, test_data, feature_names, config):
        """训练机器学习模型"""
        print(f"\n训练 {target_name} 机器学习模型...")
        
        train_features, train_targets = train_data
        test_features, test_targets = test_data
        
        # 创建时序序列
        seq_len = config['sequence_length']
        X_train, y_train = self.create_sequences(train_features, train_targets, target_idx, seq_len)
        X_test, y_test = self.create_sequences(test_features, test_targets, target_idx, seq_len)
        
        if len(X_train) < 5:
            print(f"训练数据不足，跳过 {target_name}")
            return None
        
        print(f"训练序列形状: {X_train.shape}")
        print(f"测试序列形状: {X_test.shape}")
        
        # 展平时序数据
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        
        # 创建展平后的特征名称
        flat_feature_names = []
        for i in range(seq_len):
            for name in feature_names:
                flat_feature_names.append(f"{name}_t{i}")
        
        # 特征选择
        X_train_selected, selected_features = self.select_features(X_train_flat, y_train, flat_feature_names, method='correlation')
        X_test_selected = X_test_flat[:, [i for i, name in enumerate(flat_feature_names) if name in selected_features]]
        
        # 标准化
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train_selected)
        X_test_scaled = scaler.transform(X_test_selected)
        
        # 根据配置选择模型
        if config['model_type'] == 'Lasso':
            model = Lasso(alpha=config['alpha'], random_state=42)
        elif config['model_type'] == 'Ridge':
            model = Ridge(alpha=config['alpha'], random_state=42)
        elif config['model_type'] == 'ElasticNet':
            model = ElasticNet(alpha=config['alpha'], l1_ratio=config['l1_ratio'], random_state=42)
        elif config['model_type'] == 'RandomForest':
            model = RandomForestRegressor(n_estimators=config['n_estimators'], max_depth=config['max_depth'], random_state=42)
        elif config['model_type'] == 'GradientBoosting':
            model = GradientBoostingRegressor(n_estimators=config['n_estimators'], max_depth=config['max_depth'], learning_rate=config['learning_rate'], random_state=42)
        elif config['model_type'] == 'SVR':
            model = SVR(C=config['C'], gamma=config['gamma'])
        elif config['model_type'] == 'XGBoost':
            model = xgb.XGBRegressor(n_estimators=config['n_estimators'], max_depth=config['max_depth'], learning_rate=config['learning_rate'], random_state=42)
        elif config['model_type'] == 'LightGBM':
            model = lgb.LGBMRegressor(n_estimators=config['n_estimators'], max_depth=config['max_depth'], learning_rate=config['learning_rate'], random_state=42, verbose=-1)
        else:
            print(f"未知模型类型: {config['model_type']}")
            return None
        
        # 训练模型
        print(f"  训练 {config['model_type']}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        # 计算指标
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mape = np.mean(np.abs((y_pred - y_test) / (y_test + 1e-6))) * 100
        corr = np.corrcoef(y_test, y_pred)[0, 1] if len(y_test) > 1 else 0.0
        r2 = r2_score(y_test, y_pred)
        
        print(f"  {config['model_type']}: MAPE={mape:.2f}%, 相关系数={corr:.4f}, R²={r2:.4f}")
        
        # 保存模型和缩放器
        self.models[target_name] = {
            'model': model,
            'type': config['model_type'],
            'config': config,
            'selected_features': selected_features
        }
        self.feature_scalers[target_name] = scaler
        
        return {
            'model_type': config['model_type'],
            'mse': mse,
            'mae': mae,
            'mape': mape,
            'correlation': corr,
            'r2': r2,
            'predictions': y_pred.tolist(),
            'actuals': y_test.tolist()
        }

    def save_models(self, site_name, config_type):
        """保存模型"""
        print(f"\n保存 {site_name} 的 {config_type} 模型...")
        
        # 创建模型目录
        model_dir = f"dust_models_{site_name}_{config_type}"
        os.makedirs(model_dir, exist_ok=True)
        
        for target_name, model_info in self.models.items():
            # 清理文件名中的特殊字符
            safe_target_name = target_name.replace('（', '_').replace('）', '').replace('ug/m3', 'ug_m3')
            model_path = os.path.join(model_dir, f"{safe_target_name}_model.pth")
            
            if model_info['type'] == 'LSTM':
                # 保存LSTM模型
                torch.save({
                    'model_state_dict': model_info['model'].state_dict(),
                    'model_config': model_info['config'],
                    'model_type': 'LSTM',
                    'target_name': target_name
                }, model_path)
                
                # 保存缩放器
                scaler_path = os.path.join(model_dir, f"{safe_target_name}_scaler.pkl")
                with open(scaler_path, 'wb') as f:
                    pickle.dump(self.scalers[target_name], f)
                
                feature_scaler_path = os.path.join(model_dir, f"{safe_target_name}_feature_scaler.pkl")
                with open(feature_scaler_path, 'wb') as f:
                    pickle.dump(self.feature_scalers[target_name], f)
                    
            else:
                # 保存机器学习模型
                with open(model_path, 'wb') as f:
                    pickle.dump({
                        'model': model_info['model'],
                        'config': model_info['config'],
                        'model_type': model_info['type'],
                        'target_name': target_name
                    }, f)
                
                # 保存特征缩放器
                feature_scaler_path = os.path.join(model_dir, f"{safe_target_name}_feature_scaler.pkl")
                with open(feature_scaler_path, 'wb') as f:
                    pickle.dump(self.feature_scalers[target_name], f)
        
        print(f"模型已保存到 {model_dir} 目录")

    def load_models(self, site_name, config_type):
        """加载模型"""
        print(f"\n从 dust_models_{site_name}_{config_type} 加载模型...")
        
        model_dir = f"dust_models_{site_name}_{config_type}"
        
        # 清空之前的模型
        self.models = {}
        self.scalers = {}
        self.feature_scalers = {}
        
        for target_name in self.target_columns:
            safe_target_name = target_name.replace('（', '_').replace('）', '').replace('ug/m3', 'ug_m3')
            model_path = os.path.join(model_dir, f"{safe_target_name}_model.pth")
            
            if os.path.exists(model_path):
                try:
                    # 首先尝试作为机器学习模型加载
                    with open(model_path, 'rb') as f:
                        model_data = pickle.load(f)
                    
                    model = model_data['model']
                    config = model_data['config']
                    model_type = model_data['model_type']
                    
                    # 加载特征缩放器
                    feature_scaler_path = os.path.join(model_dir, f"{safe_target_name}_feature_scaler.pkl")
                    with open(feature_scaler_path, 'rb') as f:
                        feature_scaler = pickle.load(f)
                    
                    self.models[target_name] = {
                        'model': model,
                        'type': model_type,
                        'config': config
                    }
                    self.feature_scalers[target_name] = feature_scaler
                    print(f"  ✅ {target_name}: {model_type} 模型加载成功")
                    
                except Exception as e:
                    # 如果pickle加载失败，尝试作为PyTorch模型加载
                    try:
                        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
                        model_type = checkpoint['model_type']
                        config = checkpoint['model_config']
                        
                        if model_type == 'LSTM':
                            # 加载LSTM模型
                            model = DustLSTM(
                                input_size=50,  # 硬编码特征数量
                                hidden_size=config['hidden_size'],
                                num_layers=config['num_layers'],
                                dropout=config['dropout']
                            )
                            model.load_state_dict(checkpoint['model_state_dict'])
                            model.eval()
                            
                            # 加载缩放器
                            scaler_path = os.path.join(model_dir, f"{safe_target_name}_scaler.pkl")
                            with open(scaler_path, 'rb') as f:
                                scaler = pickle.load(f)
                            
                            feature_scaler_path = os.path.join(model_dir, f"{safe_target_name}_feature_scaler.pkl")
                            with open(feature_scaler_path, 'rb') as f:
                                feature_scaler = pickle.load(f)
                            
                            self.models[target_name] = {
                                'model': model,
                                'type': 'LSTM',
                                'config': config
                            }
                            self.scalers[target_name] = scaler
                            self.feature_scalers[target_name] = feature_scaler
                            
                            print(f"  ✅ {target_name}: {model_type} 模型加载成功")
                        else:
                            print(f"  ❌ {target_name}: 未知的PyTorch模型类型")
                            
                    except Exception as e2:
                        print(f"  ❌ {target_name}: 模型加载失败 - {str(e2)}")
            else:
                print(f"  ❌ {target_name}: 模型文件不存在")
        
        print(f"成功加载 {len(self.models)} 个 {config_type} 配置的模型")

    def train_all_models(self, site_name='装车站处', config_type='enhanced_search'):
        """训练所有模型"""
        print("="*80)
        print(f"粉尘预测模型训练 - {site_name} ({config_type} 配置)")
        print("="*80)
        
        # 设置随机种子
        np.random.seed(42)
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        
        # 1. 加载数据
        df = self.load_and_preprocess_data()
        
        # 2. 数据预处理
        df_preprocessed = self.robust_data_preprocessing(df, site_name)
        
        # 3. 创建特征
        df_features = self.create_smart_features(df_preprocessed, site_name)
        
        # 4. 分割数据
        (train_features, train_targets), (test_features, test_targets), feature_names = self.split_data_temporal(df_features)
        
        print(f"训练集: {train_features.shape}")
        print(f"测试集: {test_features.shape}")
        print(f"特征数量: {len(feature_names)}")
        
        # 5. 选择配置
        if config_type == 'optimized':
            configs = self.configs['optimized_configs']
        elif config_type == 'hyperparameter_search':
            configs = self.configs['hyperparameter_search_configs']
        elif config_type == 'enhanced_search':
            configs = self.configs['enhanced_search_configs']
        else:
            raise ValueError(f"未知配置类型: {config_type}")
        
        # 6. 训练每个目标变量的模型
        results = {}
        for i, target_name in enumerate(self.target_columns):
            print(f"\n{'='*60}")
            print(f"训练模型: {target_name}")
            print(f"{'='*60}")
            
            config = configs[target_name]
            
            if config['model_type'] == 'LSTM':
                result = self.train_lstm_model(
                    target_name, i, 
                    (train_features, train_targets),
                    (test_features, test_targets),
                    feature_names,
                    config
                )
            else:
                result = self.train_ml_models(
                    target_name, i, 
                    (train_features, train_targets),
                    (test_features, test_targets),
                    feature_names,
                    config
                )
            
            if result:
                results[target_name] = result
        
        # 7. 保存模型
        self.save_models(site_name, config_type)
        
        # 8. 保存结果
        with open(f'dust_{site_name}_{config_type}_results.json', 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # 9. 打印总结
        print("\n" + "="*80)
        print(f"模型训练结果总结 ({config_type} 配置)")
        print("="*80)
        
        total_mape = 0
        valid_count = 0
        
        for target_name, result in results.items():
            print(f"\n{target_name}:")
            print(f"  最佳模型: {result['model_type']}")
            print(f"  MSE: {result['mse']:.4f}")
            print(f"  MAE: {result['mae']:.4f}")
            print(f"  MAPE: {result['mape']:.2f}%")
            print(f"  R²: {result['r2']:.4f}")
            print(f"  相关系数: {result['correlation']:.4f}")
            total_mape += result['mape']
            valid_count += 1
        
        if valid_count > 0:
            avg_mape = total_mape/valid_count
            print(f"\n平均MAPE: {avg_mape:.2f}%")
            if avg_mape < 20:
                print(f"🎉 达到目标！MAPE < 20%")
            else:
                print(f"⚠️ 未达到目标，需要进一步优化")
        
        print(f"\n结果已保存到: dust_{site_name}_{config_type}_results.json")
        print(f"模型已保存到: dust_models_{site_name}_{config_type} 目录")
        
        return results

    def predict(self, features):
        """预测"""
        predictions = {}
        
        for target_name, model_info in self.models.items():
            try:
                model = model_info['model']
                model_type = model_info['type']
                config = model_info['config']
                
                if model_type == 'LSTM':
                    # LSTM预测
                    feature_scaler = self.feature_scalers[target_name]
                    scaler = self.scalers[target_name]
                    
                    # 预处理特征
                    features_scaled = feature_scaler.transform(features.reshape(1, -1))
                    features_reshaped = features_scaled.reshape(1, config['sequence_length'], -1)
                    
                    # 预测
                    with torch.no_grad():
                        features_tensor = torch.FloatTensor(features_reshaped)
                        pred_scaled, _ = model(features_tensor)
                        pred = scaler.inverse_transform(pred_scaled.numpy()).flatten()[0]
                    
                else:
                    # 机器学习模型预测
                    feature_scaler = self.feature_scalers[target_name]
                    
                    # 预处理特征
                    features_scaled = feature_scaler.transform(features.reshape(1, -1))
                    
                    # 预测
                    pred = model.predict(features_scaled)[0]
                
                predictions[target_name] = pred
                
            except Exception as e:
                print(f"预测 {target_name} 时出错: {str(e)}")
                predictions[target_name] = None
        
        return predictions

    def compare_configs(self, site_name='装车站处'):
        """比较三种配置的性能"""
        print("\n" + "="*80)
        print("三种配置性能对比")
        print("="*80)
        
        configs = ['optimized', 'hyperparameter_search', 'enhanced_search']
        comparison_data = {}
        
        for config_type in configs:
            results_file = f'dust_{site_name}_{config_type}_results.json'
            if os.path.exists(results_file):
                with open(results_file, 'r', encoding='utf-8') as f:
                    results = json.load(f)
                
                comparison_data[config_type] = results
                
                print(f"\n{config_type.upper()} 配置:")
                total_mape = 0
                valid_count = 0
                
                for target_name, result in results.items():
                    print(f"  {target_name}: MAPE {result['mape']:.2f}%, 模型 {result['model_type']}")
                    total_mape += result['mape']
                    valid_count += 1
                
                if valid_count > 0:
                    avg_mape = total_mape / valid_count
                    print(f"  平均MAPE: {avg_mape:.2f}%")
            else:
                print(f"\n{config_type.upper()} 配置结果文件不存在")
        
        # 性能对比总结
        if len(comparison_data) >= 2:
            print(f"\n{'='*60}")
            print("性能对比总结")
            print(f"{'='*60}")
            
            # 计算平均MAPE
            avg_mape_dict = {}
            for config_type, results in comparison_data.items():
                total_mape = sum(result['mape'] for result in results.values())
                avg_mape = total_mape / len(results)
                avg_mape_dict[config_type] = avg_mape
            
            # 排序
            sorted_configs = sorted(avg_mape_dict.items(), key=lambda x: x[1])
            
            print("配置排名 (按平均MAPE):")
            for i, (config_type, avg_mape) in enumerate(sorted_configs, 1):
                print(f"  {i}. {config_type}: {avg_mape:.2f}%")
            
            print(f"\n🏆 最佳配置: {sorted_configs[0][0]} (MAPE: {sorted_configs[0][1]:.2f}%)")

def main():
    predictor = DustPredictor()
    
    print("粉尘预测解决方案 - 支持三种配置")
    print("1. optimized - 优化配置")
    print("2. hyperparameter_search - 超参数搜索配置")
    print("3. enhanced_search - 增强搜索配置")
    print("4. compare - 比较三种配置性能")
    print("5. load - 加载已保存的模型")
    
    while True:
        print("\n" + "="*60)
        choice = input("请选择操作 (1-5): ").strip()
        
        if choice == '1':
            print("\n使用优化配置训练模型...")
            results = predictor.train_all_models('装车站处', 'optimized')
            
        elif choice == '2':
            print("\n使用超参数搜索配置训练模型...")
            results = predictor.train_all_models('装车站处', 'hyperparameter_search')
            
        elif choice == '3':
            print("\n使用增强搜索配置训练模型...")
            results = predictor.train_all_models('装车站处', 'enhanced_search')
            
        elif choice == '4':
            predictor.compare_configs('装车站处')
            
        elif choice == '5':
            config_type = input("请输入要加载的配置类型 (optimized/hyperparameter_search/enhanced_search): ").strip()
            if config_type in ['optimized', 'hyperparameter_search', 'enhanced_search']:
                predictor.load_models('装车站处', config_type)
                print(f"\n{config_type} 配置的模型加载完成！")
            else:
                print("无效的配置类型")
                
        else:
            print("无效选择，请重新输入")

if __name__ == "__main__":
    main()
