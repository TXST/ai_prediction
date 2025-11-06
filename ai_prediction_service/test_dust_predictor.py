#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试粉尘预测器 - 使用无独热编码模型
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def load_dust_data():
    """加载真实的粉尘历史数据"""
    try:
        # 读取粉尘数据
        df = pd.read_excel('../dust.xls')
        print(f"粉尘数据形状: {df.shape}")
        print(f"粉尘数据列: {list(df.columns)}")
        
        # 选择装车站处的数据，取前几条用作测试
        site_data = df[df['站点名称'] == '装车站处'].head(10)
        
        if len(site_data) == 0:
            print("未找到装车站处的数据，使用第一个站点的数据")
            site_data = df.groupby('站点名称').head(5)
        
        print(f"选择了 {len(site_data)} 条数据进行测试")
        
        # 转换为预测器期望的格式
        dust_data_list = []
        for _, row in site_data.iterrows():
            # 只保留需要的列
            dust_data = {
                'PM2.5（ug/m3）': row.get('PM2.5（ug/m3）', 30.0),
                'PM10（ug/m3）': row.get('PM10（ug/m3）', 50.0),
                'TSP（ug/m3）': row.get('TSP（ug/m3）', 80.0),
                '温度（℃）': row.get('温度（℃）', 20.0),
                '湿度（%RH）': row.get('湿度（%RH）', 60.0),
                '风速（ m/s）': row.get('风速（ m/s）', 2.0),
                'timestamp': row.get('数据时间', datetime.now())
            }
            dust_data_list.append({
                'data': dust_data,
                'site_name': row.get('站点名称', '装车站处')
            })
        
        return dust_data_list
        
    except Exception as e:
        print(f"加载粉尘数据失败: {e}")
        return []

def test_dust_predictor():
    """测试粉尘预测器"""
    print("=" * 60)
    print("测试 DustPredictor - 使用无独热编码模型")
    print("=" * 60)
    
    try:
        from models.dust_predictor import DustPredictor
        
        # 使用无独热编码的模型路径
        model_path = '../dust_prediction/trend_models_corrected_mixed_no_onehot'
        config_path = 'config/dust_model_config.json'
        
        print(f"模型路径: {model_path}")
        print(f"配置路径: {config_path}")
        
        # 加载预测器
        print("\n正在加载粉尘预测器...")
        predictor = DustPredictor(model_path, config_path)
        
        # 检查模型是否加载成功
        loaded_models = [target for target in predictor.target_columns if predictor.is_model_loaded(target)]
        print(f"成功加载的模型: {loaded_models}")
        
        if not loaded_models:
            print("❌ 没有成功加载任何粉尘预测模型")
            return False
        
        # 显示每个模型的详细信息
        for target in loaded_models:
            if target in predictor.models:
                model_info = predictor.models[target]
                model_type = model_info.get('model_name', 'Unknown')
                cv_score = model_info.get('cv_score', 0.0)
                print(f"✅ {target}: {model_type} (CV分数: {cv_score:.4f})")
        
        # 加载真实数据
        dust_data_list = load_dust_data()
        if not dust_data_list:
            print("❌ 无法加载粉尘数据")
            return False
        
        print(f"\n✅ 加载了 {len(dust_data_list)} 条粉尘数据")
        
        # 测试特征工程
        print("\n" + "="*40)
        print("测试特征工程:")
        print("="*40)
        
        success_count = 0
        total_tests = 0
        
        for i, dust_item in enumerate(dust_data_list):
            print(f"\n--- 测试数据 {i+1} ---")
            dust_data = dust_item['data']
            site_name = dust_item['site_name']
            
            # 转换为DataFrame
            df = pd.DataFrame([dust_data])
            
            print(f"输入数据形状: {df.shape}")
            print(f"输入数据列: {list(df.columns)}")
            print(f"站点名称: {site_name}")
            
            # 测试特征工程
            try:
                features = predictor.create_mixed_features(df, site_name)
                print(f"✅ 特征工程成功，特征形状: {features.shape}")
                
                # 测试每个目标的预测
                for target in loaded_models:
                    total_tests += 1
                    try:
                        result = predictor.predict_trend(df, target, site_name)
                        
                        if 'error' in result:
                            print(f"  {target}: ❌ {result['error']}")
                        else:
                            trends = result.get('trends', [])
                            confidences = result.get('confidences', [])
                            model_name = result.get('model_name', 'Unknown')
                            cv_score = result.get('cv_score', 0.0)
                            
                            # trends 现在直接返回文本
                            trend_text = trends[0] if trends else "未知"
                            print(f"  {target}: ✅ 趋势 {trend_text} (置信度: {confidences[0]:.3f}, 模型: {model_name}, CV分数: {cv_score:.3f})")
                            success_count += 1
                            
                    except Exception as e:
                        print(f"  {target}: ❌ 预测异常: {str(e)}")
                        import traceback
                        traceback.print_exc()
                        
            except Exception as e:
                print(f"❌ 特征工程失败: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
        
        print("\n" + "="*60)
        print("测试结果汇总:")
        print(f"成功预测: {success_count}/{total_tests}")
        print(f"成功率: {success_count/total_tests*100:.1f}%" if total_tests > 0 else "成功率为 0%")
        print("="*60)
        
        return success_count > 0
        
    except Exception as e:
        print(f"❌ 测试粉尘预测器失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("粉尘预测器测试")
    print("使用无独热编码的模型和真实历史数据")
    
    success = test_dust_predictor()
    
    if success:
        print("\n🎉 测试完成，预测器工作正常！")
    else:
        print("\n❌ 测试失败，请检查配置和模型文件")
    
    return success

if __name__ == "__main__":
    main()
