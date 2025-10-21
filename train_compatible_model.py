# -*- coding: utf-8 -*-
"""
Обучение совместимой модели с архитектурой из model.py
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
import json
import pickle
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

# Импортируем правильную архитектуру из model.py
sys.path.append('.')
from model import LSTMModel

print("=" * 60)
print("Обучение совместимой модели")
print("=" * 60)

# Загружаем данные
data = pd.read_csv('data/currency_data_2014_processed.csv', index_col=0, parse_dates=True)
print(f"Данные загружены: {len(data)} записей")
print(f"Период: {data.index[0].date()} - {data.index[-1].date()}")

# Создаем последовательности
print(f"\nСоздаем последовательности длиной 60...")

feature_columns = ['Close', 'sma_5', 'sma_20', 'rsi', 'macd', 'volatility']
features = data[feature_columns].values
target = data['Close'].values

sequence_length = 60
X, y = [], []
for i in range(sequence_length, len(features)):
    X.append(features[i-sequence_length:i])
    y.append(target[i])

X = np.array(X)
y = np.array(y)

print(f"Создано {len(X)} последовательностей")

# Нормализуем данные
print("Нормализуем данные...")

X_reshaped = X.reshape(-1, X.shape[-1])
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X_reshaped)
X_scaled = X_scaled.reshape(X.shape)

scaler_y = StandardScaler()
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

print("Данные нормализованы")

# Разделяем данные
print("Разделяем данные...")

n = len(X)
train_size = int(n * 0.8)
val_size = int(n * 0.1)

X_train = X_scaled[:train_size]
y_train = y_scaled[:train_size]

X_val = X_scaled[train_size:train_size + val_size]
y_val = y_scaled[train_size:train_size + val_size]

X_test = X_scaled[train_size + val_size:]
y_test = y_scaled[train_size + val_size:]

print(f"Обучающая: {len(X_train)}")
print(f"Валидационная: {len(X_val)}")
print(f"Тестовая: {len(X_test)}")

# Создаем модель с правильной архитектурой
model = LSTMModel(
    input_size=X_train.shape[-1],
    hidden_size=128,
    num_layers=3,
    dropout=0.3
)

print(f"\nМодель создана с архитектурой из model.py:")
print(f"  Входной размер: {X_train.shape[-1]}")
print(f"  Скрытый размер: 128")
print(f"  Количество слоев: 3")
print(f"  Dropout: 0.3")

# Обучаем модель
print("\nНачинаем обучение...")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

print(f"Устройство: {device}")
if device.type == 'cuda':
    gpu_name = torch.cuda.get_device_name()
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {gpu_name}, VRAM: {gpu_memory:.1f} GB")

# Преобразуем в тензоры
X_train_t = torch.FloatTensor(X_train).to(device)
y_train_t = torch.FloatTensor(y_train).to(device)
X_val_t = torch.FloatTensor(X_val).to(device)
y_val_t = torch.FloatTensor(y_val).to(device)

# DataLoader
train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

# Оптимизатор
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-5)
criterion = torch.nn.MSELoss()

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 'min', patience=20, factor=0.7, min_lr=1e-6
)

# Early stopping
best_val_loss = float('inf')
patience_counter = 0
patience = 60
min_improvement = 0.00001

print(f"\nEarly stopping: patience={patience}, min_improvement={min_improvement}")
print(f"Начало обучения: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

for epoch in range(300):
    # Обучение
    model.train()
    epoch_loss = 0
    
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs.squeeze(), batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        epoch_loss += loss.item()
    
    avg_train_loss = epoch_loss / len(train_loader)
    
    # Валидация
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val_t)
        val_loss = criterion(val_outputs.squeeze(), y_val_t).item()
    
    scheduler.step(val_loss)
    
    # Early stopping
    if val_loss < best_val_loss - min_improvement:
        best_val_loss = val_loss
        patience_counter = 0
        print(f"Улучшение на эпохе {epoch+1}: {val_loss:.6f} (лучший: {best_val_loss:.6f})")
    else:
        patience_counter += 1
        if patience_counter <= 10:
            print(f"Нет улучшения {patience_counter}/{patience} (val_loss: {val_loss:.6f})")
    
    # Минимум 150 эпох
    if patience_counter >= patience and epoch >= 150:
        print(f"Early stopping на эпохе {epoch+1}")
        break
    
    # Прогресс каждые 25 эпох
    if (epoch + 1) % 25 == 0:
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Epoch [{epoch+1}/300], '
              f'Train Loss: {avg_train_loss:.6f}, '
              f'Val Loss: {val_loss:.6f}, '
              f'LR: {current_lr:.6f}')
        
        if device.type == 'cuda':
            memory_used = torch.cuda.memory_allocated() / 1024**3
            memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f'GPU Memory: {memory_used:.1f}/{memory_total:.1f} GB')

if device.type == 'cuda':
    torch.cuda.empty_cache()

# Оцениваем модель
print("\nОцениваем качество модели...")

model.eval()
with torch.no_grad():
    predictions = model(torch.FloatTensor(X_test).to(device))
    predictions = predictions.cpu().numpy()

# Обратная нормализация
y_test_original = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
predictions_original = scaler_y.inverse_transform(predictions.reshape(-1, 1)).flatten()

# Метрики
mse = mean_squared_error(y_test_original, predictions_original)
mae = mean_absolute_error(y_test_original, predictions_original)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_original, predictions_original)
mape = np.mean(np.abs((y_test_original - predictions_original) / y_test_original)) * 100

print(f"\nФинальные метрики (на исходных данных):")
print(f"  R2: {r2:.4f}")
print(f"  MAPE: {mape:.2f}%")
print(f"  RMSE: {rmse:.4f}")
print(f"  MAE: {mae:.4f}")

# Сохраняем модель в правильном формате
print("\nСохраняем совместимую модель...")

os.makedirs('models', exist_ok=True)

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
model_filename = f"COMPATIBLE_LSTM_2014_{timestamp}.pth"
scaler_filename = f"COMPATIBLE_LSTM_2014_{timestamp}_scaler.pkl"

model_path = os.path.join('models', model_filename)
torch.save({
    'model_state_dict': model.state_dict(),
    'model_type': 'LSTM',
    'input_size': X_train.shape[-1],
    'hidden_size': 128,
    'num_layers': 3,
    'dropout': 0.3
}, model_path)

# Сохраняем scaler в правильном формате
scaler_dict = {
    'close': {
        'mean': scaler_y.mean_[0],
        'std': scaler_y.scale_[0]
    }
}

for i, col in enumerate(feature_columns):
    scaler_dict[col.lower()] = {
        'mean': scaler_X.mean_[i],
        'std': scaler_X.scale_[i]
    }

scaler_path = os.path.join('models', scaler_filename)
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler_dict, f)

print(f"Модель сохранена: {model_filename}")
print(f"Scaler сохранен: {scaler_filename}")

# Анализ результатов
print(f"\n" + "=" * 60)
print("Анализ качества:")
if r2 > 0.8:
    print("  ОТЛИЧНОЕ качество! R2 > 0.8")
elif r2 > 0.6:
    print("  ХОРОШЕЕ качество! R2 > 0.6")
elif r2 > 0.4:
    print("  Среднее качество. R2 > 0.4")
else:
    print("  Низкое качество. R2 < 0.4")

if mape < 3:
    print("  ОТЛИЧНАЯ точность! MAPE < 3%")
elif mape < 5:
    print("  ХОРОШАЯ точность! MAPE < 5%")
else:
    print("  Точность можно улучшить. MAPE > 5%")

print(f"\nОбучение завершено!")
print(f"Время окончания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)

print(f"\nТеперь переименуйте модель в CORRECT_ для использования на сайте:")
print(f"  copy \"models\\{model_filename}\" \"models\\CORRECT_{model_filename}\"")
print(f"  copy \"models\\{scaler_filename}\" \"models\\CORRECT_{scaler_filename}\"")
