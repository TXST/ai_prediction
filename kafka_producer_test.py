import json
import time
import numpy as np
from datetime import datetime, timedelta
from confluent_kafka import Producer

# Kafka 配置
KAFKA_BOOTSTRAP = 'localhost:9092'
KAFKA_TOPIC = 'sensor_data'

# 传感器列表
WATER_SENSORS = ['化学需氧量', '氨氮', '溶解性总固体', 'PH值', '浑浊度', '污水流量', '进水液位', '出水液位']
DUST_SENSORS = ['TSP', 'PM2.5', 'PM10', '气压', '风速', '风向', '温度', '湿度']


def generate_single_data(timestamp, anomaly=False):
    water = {}
    cod = np.random.uniform(30, 70)
    water['化学需氧量'] = cod + np.random.uniform(50, 100) if anomaly else cod
    water['氨氮'] = 0.2 * cod + np.random.uniform(0.5, 1.0)
    water['溶解性总固体'] = 40 * cod + np.random.uniform(20, 50)
    water['PH值'] = np.random.uniform(7.0, 8.0)
    water['浑浊度'] = 1.5 * cod + np.random.uniform(2, 5)
    flow = np.random.uniform(150, 350)
    water['污水流量'] = flow
    water['进水液位'] = 0.008 * flow + np.random.uniform(0.5, 1.0)
    water['出水液位'] = water['进水液位'] - np.random.uniform(0.1, 0.2)

    dust = {}
    wind_speed = np.random.uniform(1.5, 4.5)
    pm25 = (np.random.uniform(25, 55) - 0.8 * wind_speed) + np.random.uniform(30, 50) if anomaly else (
                np.random.uniform(25, 55) - 0.8 * wind_speed)
    dust['PM2.5'] = pm25
    dust['PM10'] = 1.4 * pm25 + np.random.uniform(1, 3)
    dust['TSP'] = 1.8 * dust['PM10'] + np.random.uniform(2, 5)
    dust['气压'] = np.random.uniform(990, 1010)
    dust['风速'] = wind_speed
    dust['风向'] = np.random.uniform(0, 360)
    dust['温度'] = np.random.uniform(18, 28)
    dust['湿度'] = np.random.uniform(40, 60)

    data_json = {
        'timestamp': timestamp.isoformat(),
        'water': water,
        'dust': dust
    }
    return data_json


# 创建Producer
producer_conf = {'bootstrap.servers': KAFKA_BOOTSTRAP}
producer = Producer(producer_conf)

print("Kafka Producer started. Sending data every 5 seconds...")

start_time = datetime.now()
count = 0

while True:
    timestamp = start_time + timedelta(minutes=10 * count)
    anomaly = np.random.random() < 0.05  # 5%异常概率
    data_json = generate_single_data(timestamp, anomaly)

    # 发送到Kafka
    producer.produce(KAFKA_TOPIC, value=json.dumps(data_json, ensure_ascii=False).encode('utf-8'))
    producer.flush()

    print(f"Sent data at {timestamp.isoformat()} (anomaly: {anomaly})")

    time.sleep(2)  # 每5秒发送一次
    count += 1