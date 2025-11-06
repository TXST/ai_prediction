#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
误差追踪器
"""

import numpy as np
import json
import os
from typing import Dict, List, Optional, Any
from collections import deque
import logging

class ErrorTracker:
    """误差追踪器"""
    
    def __init__(self, config: Dict[str, Any], max_window_size: int = 1000):
        self.config = config
        self.max_window_size = max_window_size
        self.logger = logging.getLogger(__name__)
        
        # 误差记录
        self.water_errors = {}
        self.dust_errors = {}
        
        # 连续误差计数
        self.consecutive_errors = {}
        
        # 初始化
        self._init_error_tracking()
    
    def _init_error_tracking(self):
        """初始化误差追踪"""
        # 水质指标
        water_targets = ['COD', 'PH', '氨氮', 'NTU', '电导率']
        for target in water_targets:
            self.water_errors[target] = deque(maxlen=self.max_window_size)
            self.consecutive_errors[f"water_{target}"] = 0
        
        # 粉尘指标
        dust_targets = ['PM2.5（ug/m3）', 'PM10（ug/m3）', 'TSP（ug/m3）']
        for target in dust_targets:
            self.dust_errors[target] = deque(maxlen=self.max_window_size)
            self.consecutive_errors[f"dust_{target}"] = 0
    
    def record_water_error(self, target: str, predicted: float, actual: float):
        """记录水质预测误差"""
        if target not in self.water_errors:
            self.water_errors[target] = deque(maxlen=self.max_window_size)
        
        # 计算相对误差百分比
        if actual != 0:
            error_percent = abs(predicted - actual) / abs(actual) * 100
        else:
            error_percent = abs(predicted - actual) * 100
        
        self.water_errors[target].append(error_percent)
        
        # 更新连续误差计数
        key = f"water_{target}"
        threshold = self.config['retrain_trigger']['error_threshold_percent']
        
        if error_percent > threshold:
            self.consecutive_errors[key] += 1
        else:
            self.consecutive_errors[key] = 0
        
        self.logger.debug(f"水质 {target} 误差: {error_percent:.2f}%, 连续超阈值次数: {self.consecutive_errors[key]}")
    
    def record_dust_error(self, target: str, predicted_trend: str, actual_trend: str):
        """记录粉尘预测误差"""
        if target not in self.dust_errors:
            self.dust_errors[target] = deque(maxlen=self.max_window_size)
        
        # 趋势预测误差（0或1）
        error = 0 if predicted_trend == actual_trend else 100
        self.dust_errors[target].append(error)
        
        # 更新连续误差计数
        key = f"dust_{target}"
        threshold = self.config['retrain_trigger']['error_threshold_percent']
        
        if error > threshold:
            self.consecutive_errors[key] += 1
        else:
            self.consecutive_errors[key] = 0
        
        self.logger.debug(f"粉尘 {target} 趋势误差: {error}%, 连续超阈值次数: {self.consecutive_errors[key]}")
    
    def get_error_stats(self, target_type: str, target: str) -> Dict[str, float]:
        """获取误差统计"""
        errors = self.water_errors if target_type == 'water' else self.dust_errors
        
        if target not in errors or len(errors[target]) == 0:
            return {"mean": 0, "std": 0, "max": 0, "recent_mean": 0}
        
        error_array = np.array(errors[target])
        
        return {
            "mean": float(np.mean(error_array)),
            "std": float(np.std(error_array)),
            "max": float(np.max(error_array)),
            "recent_mean": float(np.mean(error_array[-10:])) if len(error_array) >= 10 else float(np.mean(error_array))
        }
    
    def should_retrain(self) -> List[str]:
        """检查是否需要重训练"""
        retrain_targets = []
        consecutive_threshold = self.config['retrain_trigger']['consecutive_errors']
        
        for key, count in self.consecutive_errors.items():
            if count >= consecutive_threshold:
                retrain_targets.append(key)
                self.logger.warning(f"{key} 连续 {count} 次误差超阈值，触发重训练")
        
        return retrain_targets
    
    def reset_consecutive_errors(self, targets: List[str] = None):
        """重置连续误差计数"""
        if targets is None:
            # 重置所有
            for key in self.consecutive_errors:
                self.consecutive_errors[key] = 0
        else:
            # 重置指定目标
            for target in targets:
                if target in self.consecutive_errors:
                    self.consecutive_errors[target] = 0
        
        self.logger.info(f"重置连续误差计数: {targets or 'all'}")
    
    def save_errors(self, filepath: str):
        """保存误差数据"""
        try:
            data = {
                'water_errors': {k: list(v) for k, v in self.water_errors.items()},
                'dust_errors': {k: list(v) for k, v in self.dust_errors.items()},
                'consecutive_errors': dict(self.consecutive_errors)
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"误差数据已保存到 {filepath}")
            
        except Exception as e:
            self.logger.error(f"保存误差数据失败: {e}")
    
    def load_errors(self, filepath: str):
        """加载误差数据"""
        try:
            if not os.path.exists(filepath):
                return
            
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 恢复误差记录
            for target, errors in data.get('water_errors', {}).items():
                if target in self.water_errors:
                    self.water_errors[target] = deque(errors, maxlen=self.max_window_size)
            
            for target, errors in data.get('dust_errors', {}).items():
                if target in self.dust_errors:
                    self.dust_errors[target] = deque(errors, maxlen=self.max_window_size)
            
            # 恢复连续误差计数
            self.consecutive_errors.update(data.get('consecutive_errors', {}))
            
            self.logger.info(f"误差数据已从 {filepath} 加载")
            
        except Exception as e:
            self.logger.error(f"加载误差数据失败: {e}")
    
    def get_summary(self) -> Dict[str, Any]:
        """获取误差摘要"""
        summary = {
            'water': {},
            'dust': {},
            'retrain_candidates': self.should_retrain()
        }
        
        # 水质误差摘要
        for target in self.water_errors:
            summary['water'][target] = self.get_error_stats('water', target)
        
        # 粉尘误差摘要
        for target in self.dust_errors:
            summary['dust'][target] = self.get_error_stats('dust', target)
        
        return summary
