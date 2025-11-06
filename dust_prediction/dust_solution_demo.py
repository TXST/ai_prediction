#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
粉尘预测解决方案演示
展示如何使用三种配置进行训练、保存和加载模型
"""

from dust_solution import DustPredictor
import numpy as np
import json

def demo_enhanced_search():
    """演示增强搜索配置"""
    print("="*80)
    print("演示：增强搜索配置 (最佳性能)")
    print("="*80)
    
    predictor = DustPredictor()
    
    # 训练模型
    print("\n1. 训练模型...")
    results = predictor.train_all_models('装车站处', 'enhanced_search')
    
    # 加载模型
    print("\n2. 加载模型...")
    predictor.load_models('装车站处', 'enhanced_search')
    
    print(f"\n✅ 增强搜索配置演示完成！")
    print(f"   平均MAPE: {sum(r['mape'] for r in results.values()) / len(results):.2f}%")
    
    return predictor, results

def demo_optimized():
    """演示优化配置"""
    print("\n" + "="*80)
    print("演示：优化配置")
    print("="*80)
    
    predictor = DustPredictor()
    
    # 训练模型
    print("\n1. 训练模型...")
    results = predictor.train_all_models('装车站处', 'optimized')
    
    print(f"\n✅ 优化配置演示完成！")
    print(f"   平均MAPE: {sum(r['mape'] for r in results.values()) / len(results):.2f}%")
    
    return results

def demo_hyperparameter_search():
    """演示超参数搜索配置"""
    print("\n" + "="*80)
    print("演示：超参数搜索配置")
    print("="*80)
    
    predictor = DustPredictor()
    
    # 训练模型
    print("\n1. 训练模型...")
    results = predictor.train_all_models('装车站处', 'hyperparameter_search')
    
    print(f"\n✅ 超参数搜索配置演示完成！")
    print(f"   平均MAPE: {sum(r['mape'] for r in results.values()) / len(results):.2f}%")
    
    return results

def demo_config_comparison():
    """演示配置比较"""
    print("\n" + "="*80)
    print("演示：配置性能比较")
    print("="*80)
    
    predictor = DustPredictor()
    predictor.compare_configs('装车站处')

def demo_model_usage():
    """演示模型使用"""
    print("\n" + "="*80)
    print("演示：模型使用")
    print("="*80)
    
    predictor = DustPredictor()
    
    # 加载最佳配置的模型
    print("\n1. 加载增强搜索配置的模型...")
    predictor.load_models('装车站处', 'enhanced_search')
    
    print(f"\n2. 已加载的模型:")
    for target_name, model_info in predictor.models.items():
        print(f"   {target_name}: {model_info['type']} 模型")
    
    print(f"\n3. 模型配置信息:")
    for target_name, model_info in predictor.models.items():
        print(f"   {target_name}:")
        print(f"     模型类型: {model_info['type']}")
        print(f"     配置: {model_info['config']}")
    
    print(f"\n✅ 模型使用演示完成！")
    print(f"   现在可以使用 predictor.predict(features) 进行预测")

def demo_file_structure():
    """演示文件结构"""
    print("\n" + "="*80)
    print("演示：生成的文件结构")
    print("="*80)
    
    import os
    
    print("\n生成的文件:")
    
    # 检查结果文件
    result_files = [
        'dust_装车站处_enhanced_search_results.json',
        'dust_装车站处_optimized_results.json', 
        'dust_装车站处_hyperparameter_search_results.json'
    ]
    
    for file in result_files:
        if os.path.exists(file):
            print(f"   ✅ {file}")
        else:
            print(f"   ❌ {file} (未生成)")
    
    # 检查模型目录
    model_dirs = [
        'dust_models_装车站处_enhanced_search',
        'dust_models_装车站处_optimized',
        'dust_models_装车站处_hyperparameter_search'
    ]
    
    print(f"\n模型目录:")
    for dir_name in model_dirs:
        if os.path.exists(dir_name):
            files = os.listdir(dir_name)
            print(f"   ✅ {dir_name}/ ({len(files)} 个文件)")
            for file in files[:3]:  # 只显示前3个文件
                print(f"      - {file}")
            if len(files) > 3:
                print(f"      ... 还有 {len(files) - 3} 个文件")
        else:
            print(f"   ❌ {dir_name}/ (未生成)")

def main():
    print("粉尘预测解决方案完整演示")
    print("="*80)
    
    try:
        # 1. 演示增强搜索配置（最佳）
        predictor, enhanced_results = demo_enhanced_search()
        
        # 2. 演示优化配置
        optimized_results = demo_optimized()
        
        # 3. 演示超参数搜索配置
        hyperparameter_results = demo_hyperparameter_search()
        
        # 4. 演示配置比较
        demo_config_comparison()
        
        # 5. 演示模型使用
        demo_model_usage()
        
        # 6. 演示文件结构
        demo_file_structure()
        
        # 7. 总结
        print("\n" + "="*80)
        print("演示总结")
        print("="*80)
        
        print(f"\n三种配置的性能对比:")
        print(f"  增强搜索配置: {sum(r['mape'] for r in enhanced_results.values()) / len(enhanced_results):.2f}% MAPE")
        print(f"  优化配置: {sum(r['mape'] for r in optimized_results.values()) / len(optimized_results):.2f}% MAPE")
        print(f"  超参数搜索配置: {sum(r['mape'] for r in hyperparameter_results.values()) / len(hyperparameter_results):.2f}% MAPE")
        
        print(f"\n🏆 推荐使用: 增强搜索配置 (最佳性能)")
        print(f"📁 模型文件: dust_models_装车站处_enhanced_search/")
        print(f"📊 结果文件: dust_装车站处_enhanced_search_results.json")
        
        print(f"\n✅ 所有演示完成！")
        
    except Exception as e:
        print(f"\n演示过程中出现错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
