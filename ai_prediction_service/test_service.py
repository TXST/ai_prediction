#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试AI预警服务
"""

import json
import time
from datetime import datetime
import numpy as np

def generate_test_water_data():
    """生成测试水质数据"""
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
            'NTU12': np.random.uniform(0.1, 5.0)
        }
    }

def generate_test_dust_data():
    """生成测试粉尘数据"""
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

def test_water_predictor():
    """测试水质预测器"""
    print("测试水质预测器...")
    
    try:
        from src.models.water_predictor import WaterPredictor
        
        predictor = WaterPredictor("models/water/", "config/water_model_config.json")
        
        # 生成测试数据
        test_data = generate_test_water_data()
        import pandas as pd
        df = pd.DataFrame([test_data['water']])
        
        # 进行预测
        predictions = predictor.predict_batch(df)
        
        print("水质预测结果:")
        for target, result in predictions.items():
            print(f"  {target}: {result}")
        
        return True
        
    except Exception as e:
        print(f"水质预测器测试失败: {e}")
        return False

def test_dust_predictor():
    """测试粉尘预测器"""
    print("测试粉尘预测器...")
    
    try:
        from src.models.dust_predictor import DustPredictor
        
        predictor = DustPredictor("models/dust/", "config/dust_model_config.json")
        
        # 生成测试数据
        test_data = generate_test_dust_data()
        import pandas as pd
        df = pd.DataFrame([test_data['dust']])
        
        # 进行预测
        predictions = predictor.predict_all_trends(df, test_data['site_name'])
        
        print("粉尘预测结果:")
        for target, result in predictions.items():
            print(f"  {target}: {result}")
        
        return True
        
    except Exception as e:
        print(f"粉尘预测器测试失败: {e}")
        return False

def test_error_tracker():
    """测试误差追踪器"""
    print("测试误差追踪器...")
    
    try:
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
        
        return True
        
    except Exception as e:
        print(f"误差追踪器测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("开始测试AI预警服务组件...")
    print("=" * 50)
    
    tests = [
        ("水质预测器", test_water_predictor),
        ("粉尘预测器", test_dust_predictor),
        ("误差追踪器", test_error_tracker)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{test_name}测试:")
        print("-" * 30)
        success = test_func()
        results.append((test_name, success))
        print(f"{test_name}测试: {'通过' if success else '失败'}")
    
    print("\n" + "=" * 50)
    print("测试结果汇总:")
    for test_name, success in results:
        status = "✅ 通过" if success else "❌ 失败"
        print(f"  {test_name}: {status}")
    
    all_passed = all(success for _, success in results)
    print(f"\n总体结果: {'✅ 所有测试通过' if all_passed else '❌ 部分测试失败'}")
    
    return all_passed

if __name__ == "__main__":
    main()
