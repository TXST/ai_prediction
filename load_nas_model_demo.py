#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NAS模型加载和预测演示
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, RobustScaler
import os
import json

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

def load_nas_model(target_name):
    """加载NAS模型"""
    model_path = f'models/nas_{target_name}_model.pth'
    
    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        return None, None, None, None
    
    print(f"加载 {target_name} NAS模型...")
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
    
    print(f"模型配置: {config}")
    print(f"模型加载成功!")
    
    return model, feature_scaler, target_scaler, config

def predict_single_value(model, feature_scaler, target_scaler, config, input_sequence):
    """预测单个值"""
    # 标准化输入序列
    n_timesteps, n_features = input_sequence.shape
    input_reshaped = input_sequence.reshape(-1, n_features)
    input_scaled_reshaped = feature_scaler.transform(input_reshaped)
    input_scaled = input_scaled_reshaped.reshape(1, n_timesteps, n_features)
    
    # 转换为张量
    input_tensor = torch.FloatTensor(input_scaled).to(device)
    
    # 预测
    with torch.no_grad():
        output_scaled, _ = model(input_tensor)
        prediction = target_scaler.inverse_transform(output_scaled.cpu().numpy()).flatten()[0]
    
    return prediction

def demo_prediction():
    """演示预测功能"""
    print("="*60)
    print("NAS模型加载和预测演示")
    print("="*60)
    
    # 目标指标
    target_columns = ['COD', 'PH', '氨氮', 'NTU', '电导率']
    
    # 加载所有模型
    models = {}
    for target_name in target_columns:
        model, feature_scaler, target_scaler, config = load_nas_model(target_name)
        if model is not None:
            models[target_name] = {
                'model': model,
                'feature_scaler': feature_scaler,
                'target_scaler': target_scaler,
                'config': config
            }
    
    print(f"\n成功加载 {len(models)} 个模型")
    
    # 模拟输入数据（实际使用时需要真实的前序数据）
    print("\n模拟预测演示:")
    print("注意：这里使用随机数据作为演示，实际使用时需要真实的前序数据")
    
    for target_name, model_info in models.items():
        config = model_info['config']
        seq_len = config['sequence_length']
        
        # 生成随机输入序列（实际使用时替换为真实数据）
        input_sequence = np.random.randn(seq_len, 136)
        
        # 预测
        prediction = predict_single_value(
            model_info['model'],
            model_info['feature_scaler'],
            model_info['target_scaler'],
            config,
            input_sequence
        )
        
        print(f"{target_name}: {prediction:.4f}")

def show_model_info():
    """显示模型信息"""
    print("\n" + "="*60)
    print("NAS模型信息")
    print("="*60)
    
    target_columns = ['COD', 'PH', '氨氮', 'NTU', '电导率']
    
    for target_name in target_columns:
        model_path = f'models/nas_{target_name}_model.pth'
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location='cpu')
            config = checkpoint['config']
            
            print(f"\n{target_name} 模型:")
            print(f"  序列长度: {config['sequence_length']}")
            print(f"  隐藏层大小: {config['hidden_size']}")
            print(f"  LSTM层数: {config['num_layers']}")
            print(f"  Dropout: {config['dropout']}")
            print(f"  学习率: {config['learning_rate']}")
            print(f"  批次大小: {config['batch_size']}")
            print(f"  权重衰减: {config['weight_decay']}")
            print(f"  标准化器: {config['scaler_type']}")
        else:
            print(f"\n{target_name} 模型: 文件不存在")

if __name__ == "__main__":
    # 显示模型信息
    show_model_info()
    
    # 演示预测
    demo_prediction()
    
    print("\n" + "="*60)
    print("演示完成")
    print("="*60)
    print("\n使用说明:")
    print("1. 所有模型已保存到 models/ 目录")
    print("2. 每个模型包含：模型权重、配置、特征标准化器、目标标准化器")
    print("3. 预测时需要提供正确长度的输入序列")
    print("4. 输入序列需要经过相同的特征工程处理")
    print("5. 模型会自动进行标准化和反标准化")
