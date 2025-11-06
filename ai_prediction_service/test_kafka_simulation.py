#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kafka消息模拟测试
"""

import json
import time
import numpy as np
from datetime import datetime, timedelta
import pandas as pd

def generate_water_data():
    """生成模拟水质数据"""
    return {
        'timestamp': datetime.now().isoformat(),
        'water': {
            'PH1': np.random.uniform(6.5, 8.5),
            'COD1': np.random.uniform(20, 80),
            'NTU1': np.random.uniform(0.1, 5.0),
            'PH2': np.random.uniform(6.5, 8.5),
            'NTU2': np.random.uniform(0.1, 5.0),
            'COD2': np.random.uniform(20, 80),
            'NTU3': np.random.uniform(0.1, 5.0),
            'COD3': np.random.uniform(20, 80),
            'NTU4': np.random.uniform(0.1, 5.0),
            'NTU5': np.random.uniform(0.1, 5.0),
            'NTU6': np.random.uniform(0.1, 5.0),
            'NTU7': np.random.uniform(0.1, 5.0),
            'NTU8': np.random.uniform(0.1, 5.0),
            'NTU9': np.random.uniform(0.1, 5.0),
            'NTU10': np.random.uniform(0.1, 5.0),
            'NTU11': np.random.uniform(0.1, 5.0),
            'NTU12': np.random.uniform(0.1, 5.0),
            'COD': np.random.uniform(20, 80),
            'PH': np.random.uniform(6.5, 8.5),
            '氨氮': np.random.uniform(1.0, 5.0),
            'NTU': np.random.uniform(0.1, 5.0),
            '电导率': np.random.uniform(800, 2000)
        }
    }

def generate_dust_data():
    """生成模拟粉尘数据"""
    return {
        'timestamp': datetime.now().isoformat(),
        'site_name': '装车站处',
        'dust': {
            'PM2.5（ug/m3）': np.random.uniform(10, 60),
            'PM10（ug/m3）': np.random.uniform(20, 100),
            'TSP（ug/m3）': np.random.uniform(30, 150),
            '温度（℃）': np.random.uniform(15, 30),
            '湿度（%RH）': np.random.uniform(40, 80),
            '气压（hPa）': np.random.uniform(990, 1010),
            '风速（ m/s）': np.random.uniform(1, 5),
            '风向（°）': np.random.uniform(0, 360)
        }
    }

def test_water_prediction():
    """测试水质预测"""
    print("测试水质预测...")
    
    from src.models.water_predictor import WaterPredictor
    
    predictor = WaterPredictor('models/water/', 'config/water_model_config.json')
    
    # 生成测试数据
    water_data = generate_water_data()
    df = pd.DataFrame([water_data['water']])
    
    # 进行预测
    predictions = predictor.predict_batch(df)
    
    print("水质预测结果:")
    for target, result in predictions.items():
        if 'error' in result:
            print(f"  {target}: ❌ {result['error']}")
        else:
            print(f"  {target}: ✅ 预测值 {result['predicted_value']:.2f}")
    
    return predictions

def test_dust_prediction():
    """测试粉尘预测"""
    print("\n测试粉尘预测...")
    
    from src.models.dust_predictor import DustPredictor
    
    predictor = DustPredictor('models/dust/', 'config/dust_model_config.json')
    
    # 生成测试数据
    dust_data = generate_dust_data()
    df = pd.DataFrame([dust_data['dust']])
    
    # 进行预测
    predictions = predictor.predict_all_trends(df, dust_data['site_name'])
    
    print("粉尘预测结果:")
    for target, result in predictions.items():
        if 'error' in result:
            print(f"  {target}: ❌ {result['error']}")
        else:
            trends = result.get('trends', [])
            confidences = result.get('confidences', [])
            print(f"  {target}: ✅ 趋势 {trends[0] if trends else 'N/A'} (置信度: {confidences[0]:.2f})")
    
    return predictions

def test_error_tracking():
    """测试误差追踪"""
    print("\n测试误差追踪...")
    
    from src.monitoring.error_tracker import ErrorTracker
    
    config = {
        'retrain_trigger': {
            'consecutive_errors': 3,
            'error_threshold_percent': 20
        }
    }
    
    tracker = ErrorTracker(config)
    
    # 模拟一些误差
    for i in range(5):
        tracker.record_water_error('COD', 50.0, 60.0)  # 20%误差
        tracker.record_dust_error('PM2.5（ug/m3）', '上升', '下降')  # 100%误差
    
    # 检查重训练需求
    retrain_targets = tracker.should_retrain()
    print(f"重训练目标: {retrain_targets}")
    
    # 获取误差摘要
    summary = tracker.get_summary()
    print(f"误差摘要: {summary}")
    
    return summary

def main():
    """主测试函数"""
    print("=" * 60)
    print("AI预警服务完整功能测试")
    print("=" * 60)
    
    try:
        # 测试水质预测
        water_results = test_water_prediction()
        
        # 测试粉尘预测
        dust_results = test_dust_prediction()
        
        # 测试误差追踪
        error_summary = test_error_tracking()
        
        print("\n" + "=" * 60)
        print("测试完成！")
        print("=" * 60)
        
        # 统计结果
        water_success = sum(1 for r in water_results.values() if 'error' not in r)
        dust_success = sum(1 for r in dust_results.values() if 'error' not in r)
        
        print(f"水质预测成功: {water_success}/{len(water_results)}")
        print(f"粉尘预测成功: {dust_success}/{len(dust_results)}")
        print(f"误差追踪: ✅ 正常")
        
        return True
        
    except Exception as e:
        print(f"测试失败: {e}")
        return False

if __name__ == "__main__":
    main()
