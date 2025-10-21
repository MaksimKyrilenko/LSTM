"""
Модуль с моделями нейросетей для прогнозирования курса валют
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional
import os
from config import *


class LSTMModel(nn.Module):
    """LSTM модель для прогнозирования курса валют"""
    
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM слои
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Полносвязные слои
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)
        
        # Dropout для регуляризации
        self.dropout = nn.Dropout(dropout)
        
        # Активационные функции
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Инициализация скрытых состояний
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # LSTM forward pass
        out, _ = self.lstm(x, (h0, c0))
        
        # Берем только последний выход
        out = out[:, -1, :]
        
        # Полносвязные слои
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.fc3(out)
        
        return out


class GRUModel(nn.Module):
    """GRU модель для прогнозирования курса валют"""
    
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super(GRUModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # GRU слои
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Полносвязные слои
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)
        
        # Dropout для регуляризации
        self.dropout = nn.Dropout(dropout)
        
        # Активационные функции
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Инициализация скрытого состояния
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # GRU forward pass
        out, _ = self.gru(x, h0)
        
        # Берем только последний выход
        out = out[:, -1, :]
        
        # Полносвязные слои
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.fc3(out)
        
        return out


class TransformerModel(nn.Module):
    """Transformer модель для прогнозирования курса валют"""
    
    def __init__(self, input_size: int, d_model: int = 64, nhead: int = 8, num_layers: int = 2, dropout: float = 0.2):
        super(TransformerModel, self).__init__()
        
        self.d_model = d_model
        
        # Проекция входных данных
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Позиционное кодирование
        self.pos_encoding = nn.Parameter(torch.randn(1000, d_model))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Полносвязные слои
        self.fc1 = nn.Linear(d_model, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)
        
        # Dropout для регуляризации
        self.dropout = nn.Dropout(dropout)
        
        # Активационные функции
        self.relu = nn.ReLU()
        
    def forward(self, x):
        seq_len = x.size(1)
        
        # Проекция входных данных
        x = self.input_projection(x)
        
        # Добавляем позиционное кодирование
        pos_enc = self.pos_encoding[:seq_len].unsqueeze(0)
        x = x + pos_enc
        
        # Transformer forward pass
        out = self.transformer(x)
        
        # Берем только последний выход
        out = out[:, -1, :]
        
        # Полносвязные слои
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.fc3(out)
        
        return out


class CurrencyPredictor:
    """Класс для обучения и использования модели прогнозирования"""
    
    def __init__(self, model_type: str = MODEL_TYPE, input_size: int = 6):
        self.model_type = model_type
        self.input_size = input_size
        self.model = None
        self.scaler = None
        
        # Настройка устройства с оптимизацией для RTX 4060 Ti
        if USE_GPU and torch.cuda.is_available():
            self.device = torch.device('cuda')
            # Оптимизируем GPU
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            # Очищаем кэш
            torch.cuda.empty_cache()
            print(f"🚀 Используется GPU: {torch.cuda.get_device_name()}")
            print(f"💾 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            self.device = torch.device('cpu')
            print(f"⚠️  Используется CPU (GPU недоступна)")
        
    def create_model(self, **kwargs):
        """Создает модель в зависимости от типа"""
        # Сохраняем параметры архитектуры
        self.hidden_size = kwargs.get('hidden_size', 64)
        self.num_layers = kwargs.get('num_layers', 2)
        self.dropout = kwargs.get('dropout', 0.2)
        
        if self.model_type == "LSTM":
            self.model = LSTMModel(input_size=self.input_size, **kwargs)
        elif self.model_type == "GRU":
            self.model = GRUModel(input_size=self.input_size, **kwargs)
        elif self.model_type == "Transformer":
            self.model = TransformerModel(input_size=self.input_size, **kwargs)
        else:
            raise ValueError(f"Неподдерживаемый тип модели: {self.model_type}")
        
        self.model = self.model.to(self.device)
        print(f"Создана модель {self.model_type}")
        
    def train_model(self, X_train, y_train, X_val=None, y_val=None, 
                   epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE):
        """Обучает модель"""
        if self.model is None:
            raise ValueError("Модель не создана. Сначала вызовите create_model()")
        
        # Очищаем GPU память перед обучением
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
            print(f"🧹 Очищена GPU память")
        
        # Преобразуем данные в тензоры
        X_train = torch.FloatTensor(X_train).to(self.device)
        y_train = torch.FloatTensor(y_train).to(self.device)
        
        if X_val is not None and y_val is not None:
            X_val = torch.FloatTensor(X_val).to(self.device)
            y_val = torch.FloatTensor(y_val).to(self.device)
        
        # Создаем DataLoader
        train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Оптимизатор и функция потерь
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()
        
        # Обучение
        self.model.train()
        train_losses = []
        val_losses = []
        
        print(f"🚀 Начинаем обучение на {self.device}")
        if self.device.type == 'cuda':
            print(f"💾 Используется VRAM: {torch.cuda.memory_allocated() / 1024**3:.1f} GB")
        
        for epoch in range(epochs):
            epoch_loss = 0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                
                outputs = self.model(batch_X)
                loss = criterion(outputs.squeeze(), batch_y)
                
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_loss)
            
            # Валидация
            if X_val is not None and y_val is not None:
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_val)
                    val_loss = criterion(val_outputs.squeeze(), y_val).item()
                    val_losses.append(val_loss)
                self.model.train()
            
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}')
                if X_val is not None and y_val is not None:
                    print(f'Validation Loss: {val_loss:.6f}')
                
                # Показываем использование GPU памяти
                if self.device.type == 'cuda':
                    memory_used = torch.cuda.memory_allocated() / 1024**3
                    memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                    print(f'💾 GPU Memory: {memory_used:.1f}/{memory_total:.1f} GB')
        
        # Очищаем память после обучения
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
            print(f"🧹 Очищена GPU память после обучения")
        
        return train_losses, val_losses
    
    def predict(self, X):
        """Делает прогноз"""
        if self.model is None:
            raise ValueError("Модель не обучена")
        
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            predictions = self.model(X_tensor)
            return predictions.cpu().numpy()
    
    def save_model(self, filepath):
        """Сохраняет модель"""
        os.makedirs(MODEL_PATH, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_type': self.model_type,
            'input_size': self.input_size,
            'hidden_size': getattr(self, 'hidden_size', 64),
            'num_layers': getattr(self, 'num_layers', 2),
            'dropout': getattr(self, 'dropout', 0.2)
        }, filepath)
        print(f"Модель сохранена в {filepath}")
    
    def load_model(self, filepath):
        """Загружает модель"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model_type = checkpoint['model_type']
        self.input_size = checkpoint['input_size']
        
        # Восстанавливаем параметры архитектуры
        self.hidden_size = checkpoint.get('hidden_size', 64)
        self.num_layers = checkpoint.get('num_layers', 2)
        self.dropout = checkpoint.get('dropout', 0.2)
        
        # Создаем модель с правильными параметрами
        self.create_model(
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout
        )
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Модель загружена из {filepath}")
        print(f"Параметры: hidden_size={self.hidden_size}, num_layers={self.num_layers}, dropout={self.dropout}")
