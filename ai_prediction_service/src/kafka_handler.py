#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kafka消息处理器
"""

import json
import time
from typing import Dict, Any, Optional, Callable
from confluent_kafka import Consumer, Producer, KafkaError
import threading
import logging

class KafkaHandler:
    """Kafka消息处理器"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.consumer = None
        self.producer = None
        self.running = False
        self.logger = logging.getLogger(__name__)
        
        # 回调函数
        self.water_callback = None
        self.dust_callback = None
        
        self._init_consumer()
        self._init_producer()
    
    def _init_consumer(self):
        """初始化消费者"""
        consumer_config = {
            'bootstrap.servers': ','.join(self.config['kafka']['bootstrap_servers']),
            'group.id': self.config['kafka']['consumer']['group_id'],
            'auto.offset.reset': self.config['kafka']['consumer']['auto_offset_reset'],
            'enable.auto.commit': True,
            'auto.commit.interval.ms': 1000
        }
        
        self.consumer = Consumer(consumer_config)
        self.logger.info("Kafka消费者初始化完成")
    
    def _init_producer(self):
        """初始化生产者"""
        producer_config = {
            'bootstrap.servers': ','.join(self.config['kafka']['bootstrap_servers']),
            'acks': 'all',
            'retries': 3,
            'retry.backoff.ms': 100
        }
        
        self.producer = Producer(producer_config)
        self.logger.info("Kafka生产者初始化完成")
    
    def set_water_callback(self, callback: Callable[[Dict[str, Any]], None]):
        """设置水质数据处理回调"""
        self.water_callback = callback
    
    def set_dust_callback(self, callback: Callable[[Dict[str, Any]], None]):
        """设置粉尘数据处理回调"""
        self.dust_callback = callback
    
    def start_consuming(self):
        """开始消费消息"""
        self.running = True
        
        # 订阅主题
        topics = [
            self.config['kafka']['consumer']['water_topic'],
            self.config['kafka']['consumer']['dust_topic']
        ]
        self.consumer.subscribe(topics)
        
        self.logger.info(f"开始消费Kafka消息，主题: {topics}")
        
        while self.running:
            try:
                msg = self.consumer.poll(timeout=1.0)
                
                if msg is None:
                    continue
                
                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        continue
                    else:
                        self.logger.error(f"Kafka错误: {msg.error()}")
                        continue
                
                # 解析消息
                try:
                    data = json.loads(msg.value().decode('utf-8'))
                    topic = msg.topic()
                    
                    # 根据主题分发到对应的处理器
                    if topic == self.config['kafka']['consumer']['water_topic']:
                        if self.water_callback:
                            self.water_callback(data)
                    elif topic == self.config['kafka']['consumer']['dust_topic']:
                        if self.dust_callback:
                            self.dust_callback(data)
                    
                except json.JSONDecodeError as e:
                    self.logger.error(f"JSON解析错误: {e}")
                except Exception as e:
                    self.logger.error(f"处理消息时出错: {e}")
                    
            except KeyboardInterrupt:
                self.logger.info("收到中断信号，停止消费")
                break
            except Exception as e:
                self.logger.error(f"消费消息时出错: {e}")
                time.sleep(1)
    
    def stop_consuming(self):
        """停止消费消息"""
        self.running = False
        if self.consumer:
            self.consumer.close()
        self.logger.info("Kafka消费者已停止")
    
    def send_water_result(self, result: Dict[str, Any]):
        """发送水质预测结果"""
        try:
            topic = self.config['kafka']['producer']['water_result_topic']
            message = json.dumps(result, ensure_ascii=False).encode('utf-8')
            
            self.producer.produce(topic, value=message)
            self.producer.flush()
            
            self.logger.info(f"发送水质预测结果到 {topic}")
            
        except Exception as e:
            self.logger.error(f"发送水质结果失败: {e}")
    
    def send_dust_result(self, result: Dict[str, Any]):
        """发送粉尘预测结果"""
        try:
            topic = self.config['kafka']['producer']['dust_result_topic']
            message = json.dumps(result, ensure_ascii=False).encode('utf-8')
            
            self.producer.produce(topic, value=message)
            self.producer.flush()
            
            self.logger.info(f"发送粉尘预测结果到 {topic}")
            
        except Exception as e:
            self.logger.error(f"发送粉尘结果失败: {e}")
    
    def close(self):
        """关闭连接"""
        self.stop_consuming()
        if self.producer:
            self.producer.flush()
        self.logger.info("Kafka连接已关闭")
