#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI预警服务主程序
"""

import json
import os
import sys
import time
import logging
import threading
from datetime import datetime
from typing import Dict, Any

# 添加src目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from kafka_handler import KafkaHandler
from models.water_predictor import WaterPredictor
from models.dust_predictor import DustPredictor
from monitoring.error_tracker import ErrorTracker

class AIPredictionService:
    """AI预警服务"""
    
    def __init__(self, config_path: str = "config/service_config.json"):
        self.config_path = config_path
        self.config = self._load_config()
        self.logger = self._setup_logging()
        
        # 初始化组件
        self.water_predictor = None
        self.dust_predictor = None
        self.kafka_handler = None
        self.error_tracker = None
        
        # 数据缓冲区
        self.water_buffer = []
        self.dust_buffer = []
        
        # 运行状态
        self.running = False
        
        self._init_components()
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            return config
        except Exception as e:
            print(f"加载配置文件失败: {e}")
            sys.exit(1)
    
    def _setup_logging(self) -> logging.Logger:
        """设置日志"""
        logger = logging.getLogger('ai_prediction_service')
        logger.setLevel(logging.INFO)
        
        # 创建日志目录
        os.makedirs('logs', exist_ok=True)
        
        # 文件处理器
        file_handler = logging.FileHandler('logs/inference.log', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        # 控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # 格式化器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def _init_components(self):
        """初始化组件"""
        try:
            # 初始化预测器
            water_model_path = self.config['model_paths']['water']
            dust_model_path = self.config['model_paths']['dust']
            
            self.water_predictor = WaterPredictor(water_model_path)
            self.dust_predictor = DustPredictor(dust_model_path)
            
            # 初始化误差追踪器
            self.error_tracker = ErrorTracker(self.config)
            
            # 初始化Kafka处理器
            self.kafka_handler = KafkaHandler(self.config)
            self.kafka_handler.set_water_callback(self._handle_water_data)
            self.kafka_handler.set_dust_callback(self._handle_dust_data)
            
            self.logger.info("所有组件初始化完成")
            
        except Exception as e:
            self.logger.error(f"初始化组件失败: {e}")
            sys.exit(1)
    
    def _handle_water_data(self, data: Dict[str, Any]):
        """处理水质数据"""
        try:
            self.logger.info(f"收到水质数据: {data.get('timestamp', 'unknown')}")
            
            # 转换为DataFrame
            water_data = data.get('water', {})
            if not water_data:
                self.logger.warning("水质数据为空")
                return
            
            # 添加时间戳
            water_data['timestamp'] = data.get('timestamp', datetime.now().isoformat())
            
            # 创建DataFrame
            import pandas as pd
            df = pd.DataFrame([water_data])
            
            # 进行预测
            predictions = self.water_predictor.predict_batch(df)
            
            # 准备结果
            result = {
                'timestamp': data.get('timestamp'),
                'type': 'water_prediction',
                'predictions': predictions,
                'raw_data': water_data
            }
            
            # 发送结果
            self.kafka_handler.send_water_result(result)
            
            # 记录到缓冲区
            self.water_buffer.append({
                'timestamp': data.get('timestamp'),
                'data': water_data,
                'predictions': predictions
            })
            
            # 保持缓冲区大小
            max_size = self.config['data_buffer']['max_size']
            if len(self.water_buffer) > max_size:
                self.water_buffer = self.water_buffer[-max_size:]
            
            self.logger.info("水质预测完成")
            
        except Exception as e:
            self.logger.error(f"处理水质数据失败: {e}")
    
    def _handle_dust_data(self, data: Dict[str, Any]):
        """处理粉尘数据"""
        try:
            self.logger.info(f"收到粉尘数据: {data.get('timestamp', 'unknown')}")
            
            # 转换为DataFrame
            dust_data = data.get('dust', {})
            if not dust_data:
                self.logger.warning("粉尘数据为空")
                return
            
            # 添加时间戳
            dust_data['timestamp'] = data.get('timestamp', datetime.now().isoformat())
            
            # 创建DataFrame
            import pandas as pd
            df = pd.DataFrame([dust_data])
            
            # 获取站点名称
            site_name = data.get('site_name', 'unknown')
            
            # 进行预测
            predictions = self.dust_predictor.predict_all_trends(df, site_name)
            
            # 准备结果
            result = {
                'timestamp': data.get('timestamp'),
                'type': 'dust_prediction',
                'site_name': site_name,
                'predictions': predictions,
                'raw_data': dust_data
            }
            
            # 发送结果
            self.kafka_handler.send_dust_result(result)
            
            # 记录到缓冲区
            self.dust_buffer.append({
                'timestamp': data.get('timestamp'),
                'site_name': site_name,
                'data': dust_data,
                'predictions': predictions
            })
            
            # 保持缓冲区大小
            max_size = self.config['data_buffer']['max_size']
            if len(self.dust_buffer) > max_size:
                self.dust_buffer = self.dust_buffer[-max_size:]
            
            self.logger.info("粉尘预测完成")
            
        except Exception as e:
            self.logger.error(f"处理粉尘数据失败: {e}")
    
    def _monitor_retrain(self):
        """监控重训练需求"""
        while self.running:
            try:
                # 检查是否需要重训练
                retrain_targets = self.error_tracker.should_retrain()
                
                if retrain_targets:
                    self.logger.warning(f"检测到重训练需求: {retrain_targets}")
                    # TODO: 实现重训练逻辑
                    # 这里可以调用重训练模块
                    
                    # 重置连续误差计数
                    self.error_tracker.reset_consecutive_errors(retrain_targets)
                
                # 保存误差数据
                self.error_tracker.save_errors('data/history/errors.json')
                
                # 等待下次检查
                time.sleep(self.config['retrain_trigger']['retrain_check_interval'])
                
            except Exception as e:
                self.logger.error(f"监控重训练时出错: {e}")
                time.sleep(60)
    
    def start(self):
        """启动服务"""
        try:
            self.running = True
            self.logger.info("启动AI预警服务...")
            
            # 启动重训练监控线程
            retrain_thread = threading.Thread(target=self._monitor_retrain, daemon=True)
            retrain_thread.start()
            
            # 开始消费Kafka消息
            self.kafka_handler.start_consuming()
            
        except KeyboardInterrupt:
            self.logger.info("收到中断信号，正在关闭服务...")
            self.stop()
        except Exception as e:
            self.logger.error(f"服务运行出错: {e}")
            self.stop()
    
    def stop(self):
        """停止服务"""
        self.running = False
        
        if self.kafka_handler:
            self.kafka_handler.close()
        
        # 保存最终状态
        self.error_tracker.save_errors('data/history/errors.json')
        
        self.logger.info("AI预警服务已停止")

def main():
    """主函数"""
    # 检查Python版本
    if sys.version_info.major < 3:
        print("错误: 需要Python 3.7+")
        sys.exit(1)
    
    # 创建服务实例
    service = AIPredictionService()
    
    # 启动服务
    service.start()

if __name__ == "__main__":
    main()
