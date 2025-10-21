"""
Модуль для прогнозирования курса валют на завтра
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os
from typing import Dict, Any, Optional

from data_loader import CurrencyDataLoader
from model import CurrencyPredictor
from config import *


class CurrencyForecaster:
    """Класс для прогнозирования курса валют на завтра"""
    
    def __init__(self, model_path: Optional[str] = None):
        self.data_loader = CurrencyDataLoader()
        self.predictor = None
        self.scaler = None
        self.model_path = model_path
        
    def load_trained_model(self, model_path: str):
        """Загружает обученную модель"""
        self.model_path = model_path
        self.predictor = CurrencyPredictor()
        
        # Определяем параметры модели по имени файла
        model_name = os.path.basename(model_path)
        if 'CORRECT_' in model_name:
            # CORRECT модели используют стандартные параметры
            print(f"🔧 Загружаем CORRECT модель с стандартными параметрами")
            self.predictor.load_model(model_path)
        else:
            # Другие модели могут иметь разные параметры
            print(f"🔧 Загружаем модель: {model_name}")
            self.predictor.load_model(model_path)
        
        # Пытаемся загрузить соответствующий scaler
        try:
            import pickle
            # Ищем scaler с тем же именем
            model_name = os.path.basename(model_path)
            if 'CORRECT_' in model_name:
                # Для CORRECT моделей ищем соответствующий scaler
                scaler_name = model_name.replace('.pth', '_scaler.pkl')
                scaler_path = os.path.join(os.path.dirname(model_path), scaler_name)
            else:
                scaler_path = model_path.replace('.pth', '_scaler.pkl')
            if os.path.exists(scaler_path):
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                print(f"✅ Scaler загружен из {scaler_path}")
            else:
                print("⚠️  Scaler не найден, будет использована стандартная нормализация")
        except Exception as e:
            print(f"⚠️  Ошибка загрузки scaler: {e}")
        
    def prepare_latest_data(self) -> np.ndarray:
        """Подготавливает последние данные для прогноза"""
        print("Подготавливаем данные для прогноза...")
        
        # Загружаем последние данные
        end_date = datetime.now().strftime('%Y-%m-%d')
        raw_data = self.data_loader.load_data(start_date=START_DATE, end_date=end_date)
        
        if raw_data is None:
            raise ValueError("Не удалось загрузить данные")
        
        # Подготавливаем признаки
        processed_data = self.data_loader.prepare_features(raw_data)
        
        # Берем последние SEQUENCE_LENGTH дней
        if len(processed_data) < SEQUENCE_LENGTH:
            raise ValueError(f"Недостаточно данных. Нужно минимум {SEQUENCE_LENGTH} дней")
        
        latest_data = processed_data.tail(SEQUENCE_LENGTH)
        
        # Выбираем признаки для модели
        feature_columns = ['close', 'sma_5', 'sma_20', 'rsi', 'macd', 'volatility']
        features = latest_data[feature_columns].values
        
        # ИСПРАВЛЕНИЕ: Используем сохраненный scaler или создаем новый
        if self.scaler is not None:
            # Используем сохраненный scaler для нормализации
            features_scaled = np.zeros_like(features)
            feature_columns = ['close', 'sma_5', 'sma_20', 'rsi', 'macd', 'volatility']
            for i, col in enumerate(feature_columns):
                if col in self.scaler:
                    mean_val = self.scaler[col]['mean']
                    std_val = self.scaler[col]['std']
                    features_scaled[:, i] = (features[:, i] - mean_val) / std_val
                else:
                    features_scaled[:, i] = features[:, i]
            print("✅ Использован сохраненный scaler для нормализации")
        else:
            # Fallback: используем стандартную нормализацию
            from sklearn.preprocessing import MinMaxScaler
            temp_scaler = MinMaxScaler()
            features_scaled = temp_scaler.fit_transform(features)
            print("⚠️  Использована стандартная нормализация (scaler не найден)")
        
        # Создаем последовательность для прогноза
        sequence = features_scaled.reshape(1, SEQUENCE_LENGTH, -1)
        
        return sequence
    
    def predict_tomorrow(self) -> Dict[str, Any]:
        """Делает прогноз курса на завтра"""
        if self.predictor is None:
            raise ValueError("Модель не загружена. Сначала загрузите модель с помощью load_trained_model()")
        
        print("Делаем прогноз курса на завтра...")
        
        # Подготавливаем данные
        sequence = self.prepare_latest_data()
        
        # Делаем прогноз
        prediction = self.predictor.predict(sequence)
        predicted_price = prediction[0][0]
        
        # ИСПРАВЛЕНИЕ: Обратная нормализация если есть scaler
        print(f"🔍 Исходный прогноз (нормализованный): {predicted_price:.6f}")
        
        if self.scaler is not None and 'close' in self.scaler:
            mean_val = self.scaler['close']['mean']
            std_val = self.scaler['close']['std']
            print(f"🔧 Параметры обратной нормализации: mean={mean_val:.2f}, std={std_val:.2f}")
            
            # Правильная обратная нормализация: x = (x_norm * std) + mean
            predicted_price = predicted_price * std_val + mean_val
            print(f"🔧 Применена обратная нормализация: {predicted_price:.2f} RUB")
        else:
            print("⚠️  Scaler не найден, прогноз может быть неправильным")
        
        # Получаем текущий курс для сравнения
        current_data = self.data_loader.load_data(
            start_date=(datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d'),
            end_date=datetime.now().strftime('%Y-%m-%d')
        )
        
        if current_data is not None and not current_data.empty:
            current_price = current_data['Close'].iloc[-1]
            change = predicted_price - current_price
            change_percent = (change / current_price) * 100
        else:
            current_price = None
            change = None
            change_percent = None
        
        # Создаем результат
        result = {
            'predicted_price': float(predicted_price),
            'current_price': float(current_price) if current_price is not None else None,
            'predicted_change': float(change) if change is not None else None,
            'predicted_change_percent': float(change_percent) if change_percent is not None else None,
            'prediction_date': datetime.now().strftime('%Y-%m-%d'),
            'target_date': (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d'),
            'model_type': self.predictor.model_type,
            'confidence': self._calculate_confidence(sequence)
        }
        
        return result
    
    def _calculate_confidence(self, sequence: np.ndarray) -> float:
        """Вычисляет уверенность в прогнозе (упрощенная версия)"""
        # Простая метрика уверенности на основе стабильности последних значений
        last_values = sequence[0, -5:, 0]  # Последние 5 значений цены
        stability = 1.0 - np.std(last_values) / np.mean(last_values)
        confidence = max(0.0, min(1.0, stability))
        return confidence
    
    def get_prediction_summary(self, simple: bool = True, result: Dict[str, Any] = None) -> str:
        """Возвращает описание прогноза.
        Args:
            simple: если True — вернуть одну строку вида
                    "Прогноз на YYYY-MM-DD: 1 USD = XX.XX RUB"
            result: уже посчитанный результат, чтобы не вызывать прогноз повторно
        """
        if result is None:
            result = self.predict_tomorrow()
        if simple:
            return f"Прогноз на {result['target_date']}: 1 USD = {result['predicted_price']:.2f} RUB"
        
        summary = (
            f"=== ПРОГНОЗ КУРСА РУБЛЯ К ДОЛЛАРУ ===\n"
            f"Дата прогноза: {result['prediction_date']}\n"
            f"Целевая дата: {result['target_date']}\n"
            f"Модель: {result['model_type']}\n\n"
            f"Текущий курс: {result['current_price']:.4f} руб/долл\n"
            f"Прогнозируемый курс: {result['predicted_price']:.4f} руб/долл\n"
        )
        if result['predicted_change'] is not None:
            direction = "рост" if result['predicted_change'] > 0 else "падение"
            summary += (
                f"Изменение: {result['predicted_change']:+.4f} руб/долл "
                f"({result['predicted_change_percent']:+.2f}%)\n"
                f"Направление: {direction}\n"
            )
        summary += f"Уверенность модели: {result['confidence']:.1%}\n"
        return summary
    
    def save_prediction(self, result: Dict[str, Any], filename: str = None):
        """Сохраняет результат прогноза в файл"""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"prediction_{timestamp}.json"
        
        os.makedirs(RESULTS_PATH, exist_ok=True)
        filepath = os.path.join(RESULTS_PATH, filename)
        
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        print(f"Прогноз сохранен в {filepath}")
    
    def get_historical_accuracy(self, days_back: int = 30) -> Dict[str, float]:
        """Оценивает точность модели на исторических данных"""
        if self.predictor is None:
            raise ValueError("Модель не загружена")
        
        print(f"Оцениваем точность модели за последние {days_back} дней...")
        
        try:
            # Загружаем исторические данные
            end_date = datetime.now().strftime('%Y-%m-%d')
            current_days = max(days_back, 30)
            X, y = np.array([]), np.array([])
            attempts = 0
            while attempts < 3:
                start_date = (datetime.now() - timedelta(days=current_days + SEQUENCE_LENGTH)).strftime('%Y-%m-%d')
                raw_data = self.data_loader.load_data(start_date=start_date, end_date=end_date)
                if raw_data is None:
                    return {"error": "Не удалось загрузить исторические данные"}
                processed_data = self.data_loader.prepare_features(raw_data)
                X, y = self.data_loader.create_sequences(processed_data)
                if len(X) > 0:
                    break
                current_days *= 2
                attempts += 1
            if len(X) == 0:
                return {"error": "Недостаточно данных для оценки"}
            
            # Нормализуем данные
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            X_reshaped = X.reshape(-1, X.shape[-1])
            X_scaled = scaler.fit_transform(X_reshaped)
            X_scaled = X_scaled.reshape(X.shape)
            
            # Делаем прогнозы
            predictions = self.predictor.predict(X_scaled)
            
            # Вычисляем метрики
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            
            mse = mean_squared_error(y, predictions)
            mae = mean_absolute_error(y, predictions)
            rmse = np.sqrt(mse)
            r2 = r2_score(y, predictions)
            mape = np.mean(np.abs((y - predictions.flatten()) / y)) * 100
            
            accuracy_metrics = {
                'mse': float(mse),
                'mae': float(mae),
                'rmse': float(rmse),
                'r2': float(r2),
                'mape': float(mape),
                'samples_tested': len(y)
            }
            
            return accuracy_metrics
            
        except Exception as e:
            print(f"Ошибка при оценке точности: {e}")
            return {"error": f"Ошибка оценки: {str(e)}"}
