"""
Модуль для загрузки и подготовки данных курса валют
"""

import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import numpy as np
from typing import Tuple, Optional
import os
from config import *


class CurrencyDataLoader:
    """Класс для загрузки и подготовки данных курса валют"""
    
    def __init__(self, currency_pair: str = CURRENCY_PAIR):
        self.currency_pair = currency_pair
        self.data = None
        
    def load_data(self, start_date: str = START_DATE, end_date: Optional[str] = END_DATE) -> pd.DataFrame:
        """
        Загружает данные курса валют
        
        Args:
            start_date: Начальная дата
            end_date: Конечная дата (None для текущей даты)
            
        Returns:
            DataFrame с данными курса
        """
        print(f"Загружаем данные для {self.currency_pair} с {start_date} по {end_date or 'сегодня'}")
        
        try:
            # Загружаем данные через yfinance
            ticker = yf.Ticker(self.currency_pair)
            self.data = ticker.history(start=start_date, end=end_date)
            
            if self.data.empty:
                raise ValueError(f"Не удалось загрузить данные для {self.currency_pair}")
                
            # Очищаем данные от NaN значений
            self.data = self.data.dropna()
            
            print(f"Загружено {len(self.data)} записей")
            print(f"Период: {self.data.index[0].date()} - {self.data.index[-1].date()}")
            
            return self.data
            
        except Exception as e:
            print(f"Ошибка при загрузке данных: {e}")
            return None
    
    def prepare_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Подготавливает признаки для модели
        
        Args:
            data: Исходные данные
            
        Returns:
            DataFrame с подготовленными признаками
        """
        df = data.copy()
        
        # Основной признак - цена закрытия
        df['close'] = df['Close']
        
        # Технические индикаторы
        df['sma_5'] = df['close'].rolling(window=5).mean()
        df['sma_20'] = df['close'].rolling(window=20).mean()
        df['ema_12'] = df['close'].ewm(span=12).mean()
        df['ema_26'] = df['close'].ewm(span=26).mean()
        
        # RSI (Relative Strength Index)
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        
        # MACD
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        
        # Волатильность
        df['volatility'] = df['close'].rolling(window=20).std()
        
        # Изменения цены
        df['price_change'] = df['close'].pct_change()
        df['price_change_abs'] = abs(df['price_change'])
        
        # Удаляем NaN значения
        df = df.dropna()
        
        return df
    
    def create_sequences(self, data: pd.DataFrame, sequence_length: int = SEQUENCE_LENGTH) -> Tuple[np.ndarray, np.ndarray]:
        """
        Создает последовательности для обучения модели
        
        Args:
            data: Подготовленные данные
            sequence_length: Длина последовательности
            
        Returns:
            Кортеж (X, y) где X - входные последовательности, y - целевые значения
        """
        # Выбираем признаки для модели
        feature_columns = ['close', 'sma_5', 'sma_20', 'rsi', 'macd', 'volatility']
        data_features = data[feature_columns].values
        
        X, y = [], []
        
        for i in range(sequence_length, len(data_features)):
            X.append(data_features[i-sequence_length:i])
            y.append(data_features[i, 0])  # Предсказываем цену закрытия
        
        return np.array(X), np.array(y)
    
    def split_data(self, X: np.ndarray, y: np.ndarray, test_size: float = VALIDATION_SPLIT) -> Tuple:
        """
        Разделяет данные на обучающую и тестовую выборки
        
        Args:
            X: Входные данные
            y: Целевые значения
            test_size: Доля тестовых данных
            
        Returns:
            Кортеж (X_train, X_test, y_train, y_test)
        """
        split_idx = int(len(X) * (1 - test_size))
        
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        print(f"Обучающая выборка: {len(X_train)} образцов")
        print(f"Тестовая выборка: {len(X_test)} образцов")
        
        return X_train, X_test, y_train, y_test
    
    def save_data(self, data: pd.DataFrame, filename: str = "currency_data.csv"):
        """
        Сохраняет данные в CSV файл
        
        Args:
            data: Данные для сохранения
            filename: Имя файла
        """
        os.makedirs(DATA_PATH, exist_ok=True)
        filepath = os.path.join(DATA_PATH, filename)
        data.to_csv(filepath)
        print(f"Данные сохранены в {filepath}")
    
    def load_saved_data(self, filename: str = "currency_data.csv") -> pd.DataFrame:
        """
        Загружает сохраненные данные из CSV файла
        
        Args:
            filename: Имя файла
            
        Returns:
            DataFrame с данными
        """
        filepath = os.path.join(DATA_PATH, filename)
        if os.path.exists(filepath):
            data = pd.read_csv(filepath, index_col=0, parse_dates=True)
            print(f"Данные загружены из {filepath}")
            return data
        else:
            print(f"Файл {filepath} не найден")
            return None
