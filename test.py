import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import matplotlib
import json
import os
from confluent_kafka import Consumer, Producer, KafkaError
import time
import joblib
import threading

# 中文字体修复
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

# 常量
WATER_SENSORS = ['化学需氧量', '氨氮', '溶解性总固体', 'PH值', '浑浊度', '污水流量', '进水液位', '出水液位']
DUST_SENSORS = ['TSP', 'PM2.5', 'PM10', '气压', '风速', '风向', '温度', '湿度']
TARGET_SENSORS = {
    'water': WATER_SENSORS,
    'dust': ['TSP', 'PM2.5', 'PM10']
}
PHYSICAL_LIMITS = {
    '化学需氧量': (0, 100), '氨氮': (0, 20), '溶解性总固体': (0, 5000), 'PH值': (0, 14),
    '浑浊度': (0, 100), '污水流量': (0, 500), '进水液位': (0, 10), '出水液位': (0, 10),
    'TSP': (0, 300), 'PM2.5': (0, 75), 'PM10': (0, 150), '气压': (900, 1100),
    '风速': (0, 20), '风向': (0, 360), '温度': (-30, 50), '湿度': (0, 100)
}
MIN_TRAIN_SAMPLES = 60  # 最小训练样本（10小时）
WINDOW_SIZE = 360  # 滑动窗口（15天）
CONVERGENCE_WINDOW = 15  # 收敛判断窗口
CONVERGENCE_THRESHOLD = 0.15  # 归一化误差阈值（15%量程）
ERROR_TRIGGER_WINDOW = 3  # 触发训练的误差窗口
CHANGE_RATE_THRESHOLD = 0.3  # 变化率阈值（30%）
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)
KAFKA_BOOTSTRAP = 'localhost:9092'
KAFKA_INPUT_TOPIC = 'sensor_data'
KAFKA_OUTPUT_TOPIC = 'alerts'


# 数据集
class SensorDataset(Dataset):
    def __init__(self, data, seq_length, target_idx, group_sensors):
        self.data = data
        self.seq_length = seq_length
        self.target_idx = target_idx
        self.feature_indices = [i for i, s in enumerate(group_sensors) if s != group_sensors[target_idx]]

    def __len__(self):
        return max(0, len(self.data) - self.seq_length - 1)

    def __getitem__(self, idx):
        input_seq = self.data[idx:idx + self.seq_length, self.feature_indices]
        target = self.data[idx + self.seq_length, self.target_idx]
        return torch.tensor(input_seq, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)


# LSTM模型
class LSTMPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim=1, num_layers=2):
        super(LSTMPredictor, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        output, (hidden, _) = self.lstm(x)
        return self.fc(hidden[-1])


# 实时系统
class RealTimeSystem:
    def __init__(self, seq_length=12, hidden_dim=64, batch_size=32, initial_lr=0.001):
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        self.batch_size = batch_size
        self.initial_lr = initial_lr
        self.min_lr = 0.0001
        self.history_data = {
            'water': pd.DataFrame(columns=WATER_SENSORS + ['timestamp'], dtype=float).assign(
                timestamp='datetime64[ns]'),
            'dust': pd.DataFrame(columns=DUST_SENSORS + ['timestamp'], dtype=float).assign(timestamp='datetime64[ns]')
        }
        self.scalers = {'water': {}, 'dust': {}}
        self.models = {'water': {}, 'dust': {}}
        self.optimizers = {'water': {}, 'dust': {}}
        self.errors = {'water': {}, 'dust': {}}
        self.thresholds = {'water': {}, 'dust': {}}
        self.convergence_status = {'water': {}, 'dust': {}}
        self.previous_values = {'water': {}, 'dust': {}}
        self.previous_predictions = {'water': {}, 'dust': {}}
        self.error_trigger_counts = {'water': {}, 'dust': {}}
        self.error_save_counter = {'water': {}, 'dust': {}}
        self.last_saved_loss = {'water': {}, 'dust': {}}
        self.initial_trained = {'water': False, 'dust': False}
        self.last_train_time = datetime.now()
        self.scaler_fitted = {'water': {}, 'dust': {}}
        self.producer = Producer({'bootstrap.servers': KAFKA_BOOTSTRAP})
        self._init_models()
        self._load_models()
        self._load_history()
        self._load_errors()

    def _init_models(self):
        for group, sensors in TARGET_SENSORS.items():
            for sensor in sensors:
                input_dim = len(WATER_SENSORS if group == 'water' else DUST_SENSORS) - 1
                self.models[group][sensor] = LSTMPredictor(input_dim, self.hidden_dim)
                self.optimizers[group][sensor] = optim.Adam(self.models[group][sensor].parameters(), lr=self.initial_lr)
                self.scalers[group][sensor] = MinMaxScaler()
                self.scaler_fitted[group][sensor] = False
                self.errors[group][sensor] = []
                self.thresholds[group][sensor] = 0
                self.convergence_status[group][sensor] = False
                self.error_trigger_counts[group][sensor] = 0
                self.error_save_counter[group][sensor] = 0
                self.last_saved_loss[group][sensor] = float('inf')
                self.previous_values[group][sensor] = None
                self.previous_predictions[group][sensor] = None

    def _load_models(self):
        for group, sensors in TARGET_SENSORS.items():
            for sensor in sensors:
                model_path = os.path.join(MODEL_DIR, f'{group}_{sensor}_model.pth')
                if os.path.exists(model_path):
                    self.models[group][sensor].load_state_dict(torch.load(model_path))
                    print(f"Loaded model for {group} {sensor}")
                optimizer_path = os.path.join(MODEL_DIR, f'{group}_{sensor}_optimizer.pth')
                if os.path.exists(optimizer_path):
                    self.optimizers[group][sensor].load_state_dict(torch.load(optimizer_path))
                scaler_path = os.path.join(MODEL_DIR, f'{group}_{sensor}_scaler.joblib')
                if os.path.exists(scaler_path):
                    self.scalers[group][sensor] = joblib.load(scaler_path)
                    self.scaler_fitted[group][sensor] = True
                    print(f"Loaded scaler for {group} {sensor}")

    def _load_history(self):
        for group in ['water', 'dust']:
            path = os.path.join(MODEL_DIR, f'{group}_history.csv')
            if os.path.exists(path):
                self.history_data[group] = pd.read_csv(path)
                print(f"Loaded history for {group}: {len(self.history_data[group])} rows")
                self.initial_trained[group] = len(self.history_data[group]) >= MIN_TRAIN_SAMPLES

    def _save_history(self):
        for group in ['water', 'dust']:
            path = os.path.join(MODEL_DIR, f'{group}_history.csv')
            mode = 'a' if os.path.exists(path) else 'w'
            header = not os.path.exists(path)
            new_data = self.history_data[group].iloc[-1:]  # 仅保存最新一行
            new_data.to_csv(path, mode=mode, header=header, index=False)

    def _load_errors(self):
        for group, sensors in TARGET_SENSORS.items():
            for sensor in sensors:
                path = os.path.join(MODEL_DIR, f'{group}_{sensor}_errors.npy')
                if os.path.exists(path):
                    self.errors[group][sensor] = list(np.load(path))
                    print(f"Loaded errors for {group} {sensor}: {len(self.errors[group][sensor])}")
                status_path = os.path.join(MODEL_DIR, f'{group}_{sensor}_convergence.json')
                if os.path.exists(status_path):
                    with open(status_path, 'r') as f:
                        self.convergence_status[group][sensor] = json.load(f)['converged']
                        print(
                            f"Loaded convergence status for {group} {sensor}: {self.convergence_status[group][sensor]}")

    def _save_errors(self):
        for group, sensors in TARGET_SENSORS.items():
            for sensor in sensors:
                np.save(os.path.join(MODEL_DIR, f'{group}_{sensor}_errors.npy'), self.errors[group][sensor])
                with open(os.path.join(MODEL_DIR, f'{group}_{sensor}_convergence.json'), 'w') as f:
                    json.dump({'converged': self.convergence_status[group][sensor]}, f)

    def _save_models(self):
        for group, sensors in TARGET_SENSORS.items():
            for sensor in sensors:
                model_path = os.path.join(MODEL_DIR, f'{group}_{sensor}_model.pth')
                torch.save(self.models[group][sensor].state_dict(), model_path)
                optimizer_path = os.path.join(MODEL_DIR, f'{group}_{sensor}_optimizer.pth')
                torch.save(self.optimizers[group][sensor].state_dict(), optimizer_path)
                if self.scaler_fitted[group][sensor]:
                    scaler_path = os.path.join(MODEL_DIR, f'{group}_{sensor}_scaler.joblib')
                    joblib.dump(self.scalers[group][sensor], scaler_path)
                    print(f"Saved scaler for {group} {sensor}")
                print(f"Saved model for {group} {sensor}")

    def _async_save(self):
        threading.Thread(target=self._save_models).start()
        threading.Thread(target=self._save_history).start()
        threading.Thread(target=self._save_errors).start()

    def add_realtime_data(self, data_json):
        try:
            timestamp = datetime.fromisoformat(data_json['timestamp'])
        except (KeyError, ValueError) as e:
            print(f"Invalid timestamp in data: {e}")
            return False
        for group, data in [('water', data_json.get('water', {})), ('dust', data_json.get('dust', {}))]:
            sensors = WATER_SENSORS if group == 'water' else DUST_SENSORS
            target_sensors = TARGET_SENSORS[group]
            if not all(s in data for s in sensors):
                print(f"{group} data missing sensors: {set(sensors) - set(data.keys())}")
                return False
            data_copy = {}
            for s in sensors:
                try:
                    value = float(data[s])
                    if np.isnan(value) or np.isinf(value):
                        value = self.history_data[group][s].mean() if len(self.history_data[group]) > 0 else \
                        PHYSICAL_LIMITS[s][0]
                    # 3σ异常过滤
                    if len(self.history_data[group]) > 10:
                        mean = self.history_data[group][s].mean()
                        std = self.history_data[group][s].std()
                        if abs(value - mean) > 3 * std:
                            value = mean
                            print(
                                f"{group} {s} anomaly detected: value={value:.2f}, mean={mean:.2f}, std={std:.2f}, replaced with mean")
                    # 物理范围过滤
                    max_limit = PHYSICAL_LIMITS[s][1] * 1.5
                    if value > max_limit:
                        value = self.history_data[group][s].mean() if len(self.history_data[group]) > 0 else \
                        PHYSICAL_LIMITS[s][0]
                        print(f"{group} {s} anomaly detected: {value:.2f} > {max_limit:.2f}, replaced with mean")
                    data_copy[s] = value
                except (ValueError, TypeError):
                    print(f"{group} {s} invalid value: {data[s]}")
                    return False
            data_copy['timestamp'] = pd.Timestamp(timestamp)
            df_new = pd.DataFrame([data_copy])[sensors + ['timestamp']]
            self.history_data[group] = pd.concat([self.history_data[group], df_new], ignore_index=True)
            if len(self.history_data[group]) > WINDOW_SIZE:
                self.history_data[group] = self.history_data[group].iloc[-WINDOW_SIZE:]
            print(f"{group} history size: {len(self.history_data[group])}")
            # 预适配Scaler
            if len(self.history_data[group]) >= self.seq_length:
                data_values = self.history_data[group][sensors].values
                data_values = np.nan_to_num(data_values, nan=np.nanmean(data_values, axis=0))
                for sensor in target_sensors:
                    if not self.scaler_fitted[group][sensor]:
                        self.scalers[group][sensor].fit(data_values[:, [sensors.index(sensor)]])
                        self.scaler_fitted[group][sensor] = True
                        print(f"Pre-fitted scaler for {group} {sensor}")
            # 延迟验证上一预测
            for sensor in target_sensors:
                if sensor in self.previous_predictions[group] and self.previous_predictions[group][sensor] is not None:
                    error = abs(self.previous_predictions[group][sensor] - data_copy[sensor])
                    self.errors[group][sensor].append(error)
                    print(f"{group} {sensor} delayed error: {error:.4f}")
                    self.thresholds[group][sensor] = np.mean(self.errors[group][sensor]) + 3 * np.std(
                        self.errors[group][sensor]) if self.errors[group][sensor] else 0
                    self._adjust_lr(group, sensor)
        return True

    def _adjust_lr(self, group, sensor):
        if len(self.errors[group][sensor]) >= 10:
            recent_mean = np.mean(self.errors[group][sensor][-10:])
            if recent_mean > self.thresholds[group][sensor]:
                for param_group in self.optimizers[group][sensor].param_groups:
                    param_group['lr'] = max(param_group['lr'] * 0.5, self.min_lr)
                    print(f"{group} {sensor} lr reduced to {param_group['lr']:.6f}")

    def train_models(self, group):
        criterion = nn.MSELoss()
        data = self.history_data[group].iloc[-WINDOW_SIZE:]
        sensors = WATER_SENSORS if group == 'water' else DUST_SENSORS
        target_sensors = TARGET_SENSORS[group]
        if len(data) < self.seq_length + 1:
            print(f"{group} data insufficient for training")
            return
        data_values = data[sensors].values
        data_values = np.nan_to_num(data_values, nan=np.nanmean(data_values, axis=0))
        for sensor in target_sensors:
            self.scalers[group][sensor].fit(data_values[:, [sensors.index(sensor)]])
            self.scaler_fitted[group][sensor] = True
        data_scaled = np.column_stack([self.scalers[group][s].transform(data_values[:, [sensors.index(s)]])
                                       if s in target_sensors else MinMaxScaler().fit_transform(
            data_values[:, [sensors.index(s)]])
                                       for s in sensors])

        for target_idx, sensor in enumerate(target_sensors):
            dataset = SensorDataset(data_scaled, self.seq_length, sensors.index(sensor), sensors)
            if len(dataset) == 0:
                print(f"{group} {sensor}: Empty dataset")
                continue
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            model = self.models[group][sensor]
            optimizer = self.optimizers[group][sensor]
            model.train()
            prev_loss = float('inf')
            for epoch in range(100):
                total_loss = 0
                for inputs, targets in loader:
                    outputs = model(inputs).squeeze()
                    loss = criterion(outputs, targets)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                avg_loss = total_loss / len(loader) if len(loader) > 0 else float('inf')
                print(f"{group} {sensor} epoch {epoch + 1}, loss: {avg_loss:.4f}")
                if avg_loss < 0.05 or abs(prev_loss - avg_loss) < 0.001:
                    print(f"{group} {sensor} early stopping at epoch {epoch + 1}")
                    break
                prev_loss = avg_loss
            model.eval()
            with torch.no_grad():
                for i in range(len(dataset)):
                    inputs, target = dataset[i]
                    pred = model(inputs.unsqueeze(0)).item()
                    error = abs(pred - target.item())
                    self.errors[group][sensor].append(error)
                self.errors[group][sensor] = self.errors[group][sensor][-1000:]
            self.thresholds[group][sensor] = np.mean(self.errors[group][sensor]) + 3 * np.std(
                self.errors[group][sensor]) if self.errors[group][sensor] else 0
            print(f"{group} {sensor} threshold: {self.thresholds[group][sensor]:.4f}")
            # 按需保存
            if self.last_saved_loss[group][sensor] == float('inf') or avg_loss < self.last_saved_loss[group][
                sensor] * 0.9:
                self._async_save()
                self.last_saved_loss[group][sensor] = avg_loss
                print(f"Saved models for {group} {sensor} due to loss improvement")

    def predict_and_detect(self, group, current_data, timestamp):
        sensors = WATER_SENSORS if group == 'water' else DUST_SENSORS
        target_sensors = TARGET_SENSORS[group]
        data = self.history_data[group].iloc[-self.seq_length:]
        if len(data) < self.seq_length:
            print(f"{group} data insufficient for prediction")
            return None
        for sensor in target_sensors:
            if not self.scaler_fitted[group][sensor]:
                print(f"{group} {sensor} scaler not fitted, skipping prediction")
                return None
        data_values = data[sensors].values
        data_values = np.nan_to_num(data_values, nan=np.nanmean(data_values, axis=0))
        data_scaled = np.column_stack([self.scalers[group][s].transform(data_values[:, [sensors.index(s)]])
                                       if s in target_sensors else MinMaxScaler().fit_transform(
            data_values[:, [sensors.index(s)]])
                                       for s in sensors])
        result = {}
        for target_idx, sensor in enumerate(target_sensors):
            model = self.models[group][sensor]
            model.eval()
            input_seq = data_scaled[:, [i for i in range(len(sensors)) if i != sensors.index(sensor)]]
            input_seq = torch.tensor(input_seq, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                pred_scaled = model(input_seq).item()
            pred = self.scalers[group][sensor].inverse_transform([[pred_scaled]])[0][0]
            current_value = current_data[sensor]
            self.previous_predictions[group][sensor] = pred
            last_value = self.previous_values[group][sensor]
            change_rate = abs(current_value - last_value) / (abs(last_value) + 1e-6) if last_value is not None else 0
            self.previous_values[group][sensor] = current_value
            error = abs(pred - current_value)
            sensor_range = PHYSICAL_LIMITS[sensor][1] - PHYSICAL_LIMITS[sensor][0]
            normalized_error = error / sensor_range if sensor_range > 0 else error
            anomaly_level = 0
            reasons = []
            if change_rate > CHANGE_RATE_THRESHOLD:
                anomaly_level += 1
                reasons.append(f"Change rate {change_rate:.2%} > {CHANGE_RATE_THRESHOLD * 100}%")
            if error > self.thresholds[group][sensor]:
                anomaly_level += 2
                reasons.append(f"Error {error:.2f} > threshold {self.thresholds[group][sensor]:.2f}")
            if current_value < PHYSICAL_LIMITS[sensor][0] or current_value > PHYSICAL_LIMITS[sensor][1]:
                anomaly_level += 3
                reasons.append("Out of physical limits")
            result[sensor] = {
                'predicted': round(pred, 2),
                'current_value': round(current_value, 2),
                'anomaly': {'level': min(5, anomaly_level), 'reasons': reasons or ['Normal']}
            }
            old_status = self.convergence_status[group][sensor]
            self.errors[group][sensor].append(error)
            if len(self.errors[group][sensor]) >= CONVERGENCE_WINDOW:
                recent_mean = np.mean(self.errors[group][sensor][-CONVERGENCE_WINDOW:])
                normalized_recent_mean = recent_mean / sensor_range if sensor_range > 0 else recent_mean
                self.convergence_status[group][sensor] = normalized_recent_mean < CONVERGENCE_THRESHOLD
                print(
                    f"{group} {sensor} recent error mean: {recent_mean:.4f}, normalized: {normalized_recent_mean:.4f}, converged: {self.convergence_status[group][sensor]}")
                if result[sensor]['anomaly']['level'] > 0:
                    print(f"Partial alert for {group} {sensor}: {json.dumps(result[sensor], ensure_ascii=False)}")
            if error > self.thresholds[group][sensor]:
                self.error_trigger_counts[group][sensor] += 1
            else:
                self.error_trigger_counts[group][sensor] = 0
            # 按需保存误差
            self.error_save_counter[group][sensor] += 1
            if self.error_save_counter[group][sensor] >= 10 or self.convergence_status[group][sensor] != old_status:
                self._async_save()
                self.error_save_counter[group][sensor] = 0
        return result

    def send_alert(self, group, result, timestamp):
        alert_json = {'group': group, 'timestamp': timestamp.isoformat(), 'sensors': result}
        self.producer.produce(KAFKA_OUTPUT_TOPIC, value=json.dumps(alert_json, ensure_ascii=False).encode('utf-8'))
        self.producer.flush()
        print(f"Sent alert for {group}: {json.dumps(alert_json, ensure_ascii=False)}")

    def should_train(self, group):
        now = datetime.now()
        if (now - self.last_train_time) >= timedelta(hours=1):
            print(f"{group} training triggered: hourly schedule")
            return True
        for sensor in TARGET_SENSORS[group]:
            if self.error_trigger_counts[group][sensor] >= ERROR_TRIGGER_WINDOW:
                print(f"{group} training triggered: {sensor} error exceeded threshold {ERROR_TRIGGER_WINDOW} times")
                return True
        return False


# 主程序
if __name__ == "__main__":
    import sys

    if sys.version_info.major < 3:
        print("Error: This script requires Python 3.7+. Current version:", sys.version)
        sys.exit(1)

    system = RealTimeSystem()
    consumer_conf = {
        'bootstrap.servers': KAFKA_BOOTSTRAP,
        'group.id': 'mining_monitor_002',
        'auto.offset.reset': 'earliest'
    }
    consumer = Consumer(consumer_conf)
    consumer.subscribe([KAFKA_INPUT_TOPIC])

    print("Starting Kafka consumer...")
    while True:
        msg = consumer.poll(1.0)
        if msg is None:
            continue
        if msg.error():
            if msg.error().code() == KafkaError._PARTITION_EOF:
                continue
            else:
                print(f"Kafka error: {msg.error()}")
                continue
        try:
            data_json = json.loads(msg.value().decode('utf-8'))
        except json.JSONDecodeError as e:
            print(f"Invalid JSON: {e}")
            continue
        if system.add_realtime_data(data_json):
            for group in ['water', 'dust']:
                current_data = data_json.get(group, {})
                timestamp = datetime.fromisoformat(data_json['timestamp'])
                if len(system.history_data[group]) >= MIN_TRAIN_SAMPLES and not system.initial_trained[group]:
                    print(f"Initial training for {group}")
                    system.train_models(group)
                    system._async_save()
                    system.initial_trained[group] = True
                    system.last_train_time = datetime.now()
                result = system.predict_and_detect(group, current_data, timestamp)
                if result:
                    converged_sensors = sum(
                        1 for sensor in TARGET_SENSORS[group] if system.convergence_status[group].get(sensor, False))
                    total_sensors = len(TARGET_SENSORS[group])
                    converged = converged_sensors / total_sensors >= 0.5
                    if converged:
                        system.send_alert(group, result, timestamp)
                    else:
                        print(f"{group} 模型未收敛 ({converged_sensors}/{total_sensors} sensors converged)")
                if system.should_train(group):
                    system.train_models(group)
                    system.last_train_time = datetime.now()
                    print(f"{group} trained")
        time.sleep(0.1)