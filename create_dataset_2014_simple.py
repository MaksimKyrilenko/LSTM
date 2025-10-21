# -*- coding: utf-8 -*-
"""
Создание нового датасета с 2014 года
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
import json

def create_dataset_2014():
    """Создает новый датасет с 2014 года"""
    print("=" * 60)
    print("Создание нового датасета с 2014 года")
    print("=" * 60)
    
    try:
        # Загружаем данные с 2014 года
        print("\nЗагружаем данные RUB=X с 2014-01-01...")
        
        ticker = yf.Ticker("RUB=X")
        data = ticker.history(start="2014-01-01", end=None)
        
        if data.empty:
            print("ОШИБКА: Не удалось загрузить данные")
            return False
        
        print(f"Загружено {len(data)} записей")
        print(f"Период: {data.index[0].date()} - {data.index[-1].date()}")
        print(f"Диапазон курса: {data['Close'].min():.2f} - {data['Close'].max():.2f} RUB")
        
        # Заполняем пропуски
        data = data.ffill().bfill()
        
        # Создаем технические индикаторы
        print("\nСоздаем технические индикаторы...")
        df = data.copy()
        
        # Скользящие средние
        df['sma_5'] = df['Close'].rolling(window=5).mean()
        df['sma_20'] = df['Close'].rolling(window=20).mean()
        df['sma_50'] = df['Close'].rolling(window=50).mean()
        
        # EMA
        df['ema_12'] = df['Close'].ewm(span=12).mean()
        df['ema_26'] = df['Close'].ewm(span=26).mean()
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['bb_middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        
        # MACD
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        
        # Волатильность
        df['volatility'] = df['Close'].pct_change().rolling(window=20).std()
        
        # Изменение цены
        df['price_change'] = df['Close'].pct_change()
        df['price_change_abs'] = df['price_change'].abs()
        
        # Удаляем NaN
        df = df.dropna()
        
        print(f"Создано {len(df.columns)} признаков")
        print(f"Размер после обработки: {len(df)} записей")
        
        # Сохраняем данные
        df.to_csv('data/currency_data_2014_processed.csv')
        print("\nДанные сохранены: data/currency_data_2014_processed.csv")
        
        # Создаем конфигурацию
        config = {
            'dataset_name': 'currency_data_2014',
            'start_date': df.index[0].strftime('%Y-%m-%d'),
            'end_date': df.index[-1].strftime('%Y-%m-%d'),
            'total_records': len(df),
            'sequence_length': 60,
            'train_ratio': 0.8,
            'val_ratio': 0.1,
            'test_ratio': 0.1,
            'model_config': {
                'batch_size': 16,
                'hidden_size': 128,
                'num_layers': 3,
                'dropout': 0.3,
                'learning_rate': 0.0005,
                'epochs': 300,
                'patience': 60,
                'min_improvement': 0.00001
            }
        }
        
        with open('data/training_config_2014.json', 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        print("Конфигурация сохранена: data/training_config_2014.json")
        
        print("\n" + "=" * 60)
        print("Датасет с 2014 года создан успешно!")
        print("=" * 60)
        print(f"Размер: {len(df)} записей")
        print(f"Период: {df.index[0].date()} - {df.index[-1].date()}")
        print("\nТеперь запустите обучение:")
        print("  py train_2014.py")
        
        return True
        
    except Exception as e:
        print(f"\nОШИБКА: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    os.makedirs('data', exist_ok=True)
    create_dataset_2014()

