FROM python:3.9-slim

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    gcc g++ \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY src/ ./src/
COPY config/ ./config/

# 创建必要的目录
RUN mkdir -p data/buffer data/history logs models/water models/dust

# 设置环境变量
ENV PYTHONUNBUFFERED=1
ENV TORCH_HOME=/app/.cache/torch

# 暴露端口（如果有健康检查API）
EXPOSE 8080

# 启动服务
CMD ["python", "-u", "src/main.py"]
