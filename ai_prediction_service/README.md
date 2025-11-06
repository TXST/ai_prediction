# AI预警服务 Docker部署方案

## 项目概述

AI预警服务是一个基于机器学习的实时预测系统，支持水质和粉尘预测。服务通过Kafka接收实时数据，使用预训练的深度学习模型进行预测，并将结果发送回Kafka。

## 功能特性

- **水质预测**: 基于NAS优化的LSTM模型，预测COD、PH、氨氮、NTU、电导率
- **粉尘预测**: 基于混合站点趋势分类模型，预测PM2.5、PM10、TSP趋势
- **实时监控**: 误差追踪和自动重训练触发
- **Docker部署**: 容器化部署，支持水平扩展
- **Kafka集成**: 异步消息处理，高吞吐量

## 项目结构

```
ai_prediction_service/
├── Dockerfile                    # Docker镜像构建文件
├── docker-compose.yml           # 本地测试用Docker Compose
├── requirements.txt             # Python依赖
├── config/                      # 配置文件
│   ├── service_config.json     # 服务配置
│   ├── water_model_config.json # 水质模型配置
│   └── dust_model_config.json  # 粉尘模型配置
├── models/                      # 预训练模型
│   ├── water/                  # 水质模型文件
│   └── dust/                   # 粉尘模型文件
├── src/                        # 源代码
│   ├── main.py                 # 服务入口
│   ├── models/                 # 预测器
│   ├── monitoring/             # 监控模块
│   └── kafka_handler.py        # Kafka处理
└── logs/                       # 日志文件
```

## 快速开始

### 1. 环境要求

- Docker 20.10+
- Docker Compose 2.0+
- Python 3.9+ (本地开发)

### 2. 本地测试

```bash
# 克隆项目
git clone <repository-url>
cd ai_prediction_service

# 安装依赖
pip install -r requirements.txt

# 运行测试
python test_complete_service.py
```

### 3. Docker部署

```bash
# 构建镜像
docker build -t ai-prediction-service .

# 运行容器
docker run -d \
  --name ai-prediction-service \
  -e KAFKA_BOOTSTRAP_SERVERS=your-kafka-server:9092 \
  -p 8080:8080 \
  ai-prediction-service
```

### 4. Docker Compose部署

```bash
# 启动完整服务栈
docker-compose up -d

# 查看日志
docker-compose logs -f ai-prediction-service

# 停止服务
docker-compose down
```

## 配置说明

### 服务配置 (config/service_config.json)

```json
{
  "kafka_bootstrap_servers": "kafka:9092",
  "kafka_input_topic": "sensor_data",
  "kafka_output_topic": "prediction_alerts",
  "retrain_error_threshold_pct": 0.10,
  "retrain_consecutive_errors": 5,
  "retrain_min_samples": 60,
  "retrain_window_size": 360,
  "retrain_interval_hours": 24
}
```

### 模型配置

- **水质模型**: 基于NAS优化的LSTM，支持5个目标变量
- **粉尘模型**: 基于混合站点趋势分类，支持3个目标变量

## API接口

### 预测接口

#### 水质预测
```json
{
  "timestamp": "2025-10-18T17:32:24.916696",
  "type": "water_quality",
  "data": {
    "PH1": 7.2, "COD1": 45.6, "NTU1": 1.2,
    "PH2": 7.1, "NTU2": 1.1, "COD2": 44.8,
    "NTU3": 1.0, "COD3": 43.2, "NTU4": 0.9,
    "NTU5": 0.8, "NTU6": 0.7, "NTU7": 0.6,
    "NTU8": 0.5, "NTU9": 0.4, "NTU10": 0.3,
    "NTU11": 0.2, "NTU12": 0.1,
    "COD": 40.0, "PH": 7.0, "氨氮": 2.5,
    "NTU": 1.0, "电导率": 1200.0
  }
}
```

#### 粉尘预测
```json
{
  "timestamp": "2025-10-18T17:32:24.916696",
  "type": "dust",
  "data": {
    "site_name": "装车站处",
    "PM2.5（ug/m3）": 30.0,
    "PM10（ug/m3）": 50.0,
    "TSP（ug/m3）": 80.0,
    "温度（℃）": 20.0,
    "湿度（%RH）": 60.0,
    "气压（hPa）": 1013.0,
    "风速（ m/s）": 2.0,
    "风向（°）": 180.0
  }
}
```

### 预测结果

#### 水质预测结果
```json
{
  "COD": {"predicted_value": 6.65, "confidence": 0.8},
  "PH": {"predicted_value": 7.77, "confidence": 0.8},
  "氨氮": {"predicted_value": 0.90, "confidence": 0.8},
  "NTU": {"predicted_value": 5.77, "confidence": 0.8},
  "电导率": {"predicted_value": 747.88, "confidence": 0.8}
}
```

#### 粉尘预测结果
```json
{
  "PM2.5（ug/m3）": {"trends": ["下降"], "confidences": [0.62]},
  "PM10（ug/m3）": {"trends": ["下降"], "confidences": [1.00]},
  "TSP（ug/m3）": {"trends": ["下降"], "confidences": [0.55]}
}
```

## 监控和重训练

### 误差监控

服务会自动监控预测误差，当连续N次预测误差超过阈值时，会触发重训练：

- **误差阈值**: 可配置（默认10%）
- **连续错误次数**: 可配置（默认5次）
- **重训练方式**: 先微调，后完整重训练

### 重训练流程

1. **微调模式**: 加载现有模型，用新数据训练少量epoch
2. **完整重训练**: 如果微调效果不佳，进行完整重训练
3. **模型替换**: 新模型验证通过后，热替换线上模型

## 故障排查

### 常见问题

1. **模型加载失败**
   - 检查模型文件是否存在
   - 检查文件权限
   - 查看日志中的具体错误信息

2. **预测失败**
   - 检查输入数据格式
   - 检查特征维度是否匹配
   - 查看模型配置

3. **Kafka连接失败**
   - 检查Kafka服务是否运行
   - 检查网络连接
   - 检查Kafka配置

### 日志查看

```bash
# 查看容器日志
docker logs ai-prediction-service

# 查看实时日志
docker logs -f ai-prediction-service

# 查看特定日志文件
docker exec ai-prediction-service tail -f logs/inference.log
```

## 性能优化

### 资源要求

- **CPU**: 最少2核，推荐4核
- **内存**: 最少4GB，推荐8GB
- **存储**: 最少10GB，推荐20GB

### 优化建议

1. **模型缓存**: 使用模型缓存减少加载时间
2. **批处理**: 支持批量预测提高吞吐量
3. **异步处理**: 使用异步Kafka处理提高并发
4. **资源限制**: 设置合理的Docker资源限制

## 安全考虑

1. **网络安全**: 使用防火墙限制访问
2. **数据加密**: 敏感数据传输加密
3. **访问控制**: 实现Kafka访问控制
4. **日志安全**: 避免在日志中记录敏感信息

## 扩展性

### 水平扩展

- 支持多个服务实例并行运行
- 使用Kafka分区实现负载均衡
- 支持Kubernetes部署

### 功能扩展

- 支持更多预测目标
- 支持更多模型类型
- 支持实时特征工程
- 支持A/B测试

## 维护指南

### 定期维护

1. **日志清理**: 定期清理旧日志文件
2. **模型更新**: 定期更新模型文件
3. **性能监控**: 监控服务性能指标
4. **备份恢复**: 定期备份配置和模型

### 版本升级

1. **备份数据**: 备份当前配置和模型
2. **测试环境**: 在测试环境验证新版本
3. **灰度发布**: 逐步替换生产环境
4. **回滚准备**: 准备回滚方案

## 联系支持

如有问题，请联系技术支持团队或查看项目文档。

---

**版本**: 1.0.0  
**最后更新**: 2025-10-18  
**维护者**: AI团队