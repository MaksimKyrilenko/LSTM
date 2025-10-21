"""
Универсальное обучение модели на GPU с автоматической оптимизацией
"""

import os
import sys
import torch
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional

def check_gpu():
    """Проверяет и настраивает GPU"""
    if not torch.cuda.is_available():
        print("❌ CUDA недоступна. Установите PyTorch с CUDA:")
        print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        return False
    
    gpu_name = torch.cuda.get_device_name()
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    
    print(f"🎮 GPU: {gpu_name}")
    print(f"💾 VRAM: {gpu_memory:.1f} GB")
    
    # Оптимизируем GPU
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.cuda.empty_cache()
    
    return True

def get_optimal_config():
    """Возвращает оптимальную конфигурацию для текущего GPU"""
    if not torch.cuda.is_available():
        return {
            'batch_size': 16,
            'hidden_size': 32,
            'num_layers': 2,
            'dropout': 0.2,
            'learning_rate': 0.001,
            'epochs': 50
        }
    
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    
    if gpu_memory >= 8:  # RTX 4060 Ti, RTX 3070, etc.
        return {
            'batch_size': 32,
            'hidden_size': 64,
            'num_layers': 2,
            'dropout': 0.3,
            'learning_rate': 0.001,
            'epochs': 100,
            'patience': 25  # Увеличено с 15 до 25
        }
    elif gpu_memory >= 4:  # GTX 1060, RTX 3050, etc.
        return {
            'batch_size': 16,
            'hidden_size': 32,
            'num_layers': 2,
            'dropout': 0.2,
            'learning_rate': 0.001,
            'epochs': 80,
            'patience': 20  # Увеличено с 12 до 20
        }
    else:  # Меньше 4GB
        return {
            'batch_size': 8,
            'hidden_size': 16,
            'num_layers': 1,
            'dropout': 0.1,
            'learning_rate': 0.001,
            'epochs': 60,
            'patience': 15  # Увеличено с 10 до 15
        }

class UniversalTrainer:
    """Универсальный тренер с автоматической оптимизацией"""
    
    def __init__(self):
        from trainer import ModelTrainer
        self.trainer = ModelTrainer()
        self.config = get_optimal_config()
        
    def train_universal_model(self, model_type: str = "LSTM", 
                            years_back: int = 2, 
                            custom_config: Optional[Dict] = None):
        """Универсальное обучение с автоматической оптимизацией"""
        
        # Используем кастомную конфигурацию если предоставлена
        if custom_config:
            self.config.update(custom_config)
        
        print(f"🚀 Универсальное обучение модели {model_type}")
        print(f"📅 Период данных: {years_back} лет")
        print(f"⚙️  Конфигурация:")
        for key, value in self.config.items():
            print(f"   {key}: {value}")
        
        # Подготавливаем данные
        print(f"\n📊 Подготовка данных...")
        try:
            # Загружаем данные за указанный период
            import pandas as pd
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - pd.Timedelta(days=years_back*365)).strftime('%Y-%m-%d')
            
            raw_data = self.trainer.data_loader.load_data(start_date=start_date, end_date=end_date)
            if raw_data is None:
                raise ValueError("Не удалось загрузить данные")
            
            print(f"✅ Загружено {len(raw_data)} записей за {start_date} - {end_date}")
            
            # Подготавливаем признаки
            processed_data = self.trainer.data_loader.prepare_features(raw_data)
            
            # Создаем последовательности
            X, y = self.trainer.data_loader.create_sequences(processed_data)
            
            # Нормализуем данные
            X_reshaped = X.reshape(-1, X.shape[-1])
            X_scaled = self.trainer.scaler.fit_transform(X_reshaped)
            X_scaled = X_scaled.reshape(X.shape)
            
            # Разделяем данные
            X_train, X_test, y_train, y_test = self.trainer.data_loader.split_data(X_scaled, y)
            
            # Дополнительно разделяем на validation
            val_size = int(len(X_train) * 0.2)
            X_val = X_train[-val_size:]
            y_val = y_train[-val_size:]
            X_train = X_train[:-val_size]
            y_train = y_train[:-val_size]
            
            print(f"📈 Размеры данных:")
            print(f"   Обучающая: {len(X_train)}")
            print(f"   Валидационная: {len(X_val)}")
            print(f"   Тестовая: {len(X_test)}")
            
        except Exception as e:
            print(f"❌ Ошибка подготовки данных: {e}")
            return None
        
        # Создаем и обучаем модель
        print(f"\n🧠 Создание и обучение модели...")
        try:
            from model import CurrencyPredictor
            
            predictor = CurrencyPredictor(model_type=model_type, input_size=X_train.shape[-1])
            predictor.create_model(
                hidden_size=self.config['hidden_size'],
                num_layers=self.config['num_layers'],
                dropout=self.config['dropout']
            )
            
            # Обучаем с early stopping
            train_losses, val_losses = self._train_with_early_stopping(
                predictor, X_train, y_train, X_val, y_val
            )
            
            # Оцениваем модель
            metrics = self._evaluate_model(predictor, X_test, y_test)
            
            # Сохраняем модель
            model_filename = f"UNIVERSAL_{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth"
            model_path = os.path.join('models', model_filename)
            predictor.save_model(model_path)
            
            print(f"\n✅ Модель сохранена: {model_filename}")
            print(f"📊 Финальные метрики:")
            print(f"   R²: {metrics['r2']:.4f}")
            print(f"   MAPE: {metrics['mape']:.2f}%")
            print(f"   RMSE: {metrics['rmse']:.4f}")
            
            return predictor, metrics
            
        except Exception as e:
            print(f"❌ Ошибка обучения: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _train_with_early_stopping(self, predictor, X_train, y_train, X_val, y_val):
        """Обучение с early stopping"""
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        
        # Преобразуем в тензоры
        X_train = torch.FloatTensor(X_train).to(predictor.device)
        y_train = torch.FloatTensor(y_train).to(predictor.device)
        X_val = torch.FloatTensor(X_val).to(predictor.device)
        y_val = torch.FloatTensor(y_val).to(predictor.device)
        
        # Создаем DataLoader
        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=self.config['batch_size'], shuffle=True)
        
        # Оптимизатор и scheduler
        optimizer = torch.optim.Adam(predictor.model.parameters(), lr=self.config['learning_rate'])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
        criterion = torch.nn.MSELoss()
        
        # Early stopping с улучшенной логикой
        best_val_loss = float('inf')
        patience_counter = 0
        train_losses = []
        val_losses = []
        min_improvement = 0.001  # Минимальное улучшение для сброса patience
        
        print(f"🚀 Начинаем обучение на {predictor.device}")
        print(f"⏰ Early stopping: patience={self.config['patience']}, min_improvement={min_improvement}")
        
        for epoch in range(self.config['epochs']):
            # Обучение
            predictor.model.train()
            epoch_loss = 0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = predictor.model(batch_X)
                loss = criterion(outputs.squeeze(), batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_train_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            # Валидация
            predictor.model.eval()
            with torch.no_grad():
                val_outputs = predictor.model(X_val)
                val_loss = criterion(val_outputs.squeeze(), y_val).item()
                val_losses.append(val_loss)
            
            # Обновляем learning rate
            scheduler.step(val_loss)
            
            # Улучшенный early stopping
            if val_loss < best_val_loss - min_improvement:
                best_val_loss = val_loss
                patience_counter = 0
                print(f"✅ Улучшение на эпохе {epoch+1}: {val_loss:.6f} (лучший: {best_val_loss:.6f})")
            else:
                patience_counter += 1
                print(f"⏳ Нет улучшения {patience_counter}/{self.config['patience']} (val_loss: {val_loss:.6f})")
            
            # Не останавливаемся слишком рано (минимум 20 эпох)
            if patience_counter >= self.config['patience'] and epoch >= 20:
                print(f"🛑 Early stopping на эпохе {epoch+1} (patience исчерпан)")
                break
            
            # Выводим прогресс
            if (epoch + 1) % 10 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                print(f'Epoch [{epoch+1}/{self.config["epochs"]}], '
                      f'Train Loss: {avg_train_loss:.6f}, '
                      f'Val Loss: {val_loss:.6f}, '
                      f'LR: {current_lr:.6f}')
                
                # Показываем использование GPU памяти
                if predictor.device.type == 'cuda':
                    memory_used = torch.cuda.memory_allocated() / 1024**3
                    memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                    print(f'💾 GPU Memory: {memory_used:.1f}/{memory_total:.1f} GB')
        
        # Очищаем память
        if predictor.device.type == 'cuda':
            torch.cuda.empty_cache()
        
        return train_losses, val_losses
    
    def _evaluate_model(self, predictor, X_test, y_test):
        """Оценивает качество модели"""
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        predictions = predictor.predict(X_test)
        
        mse = mean_squared_error(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)
        mape = np.mean(np.abs((y_test - predictions.flatten()) / y_test)) * 100
        
        return {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'mape': mape
        }

def main():
    """Основная функция"""
    print("🚀 Универсальное обучение модели на GPU")
    print("=" * 60)
    
    # Проверяем GPU
    if not check_gpu():
        print("⚠️  Обучение будет на CPU (медленно)")
    
    # Получаем оптимальную конфигурацию
    config = get_optimal_config()
    print(f"\n⚙️  Автоматическая конфигурация:")
    for key, value in config.items():
        print(f"   {key}: {value}")
    
    # Выбираем параметры
    print(f"\n🎯 Настройки обучения:")
    
    try:
        model_type = input("Тип модели (LSTM/GRU/Transformer) [LSTM]: ").strip() or "LSTM"
        years_back = int(input("Период данных в годах [2]: ") or "2")
        
        # Дополнительные настройки
        custom_epochs = input(f"Количество эпох [{config['epochs']}] (Enter для авто): ").strip()
        if custom_epochs:
            config['epochs'] = int(custom_epochs)
        
        custom_batch = input(f"Размер батча [{config['batch_size']}] (Enter для авто): ").strip()
        if custom_batch:
            config['batch_size'] = int(custom_batch)
        
    except (ValueError, KeyboardInterrupt):
        print("\n❌ Отменено")
        return
    
    # Запускаем обучение
    print(f"\n🚀 Начинаем универсальное обучение...")
    print(f"⏰ Время начала: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        trainer = UniversalTrainer()
        result = trainer.train_universal_model(
            model_type=model_type,
            years_back=years_back,
            custom_config=config
        )
        
        if result:
            predictor, metrics = result
            print(f"\n✅ Обучение завершено успешно!")
            print(f"⏰ Время окончания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Анализ результатов
            print(f"\n📊 Анализ качества:")
            if metrics['r2'] > 0.8:
                print("🎉 Отличное качество! R² > 0.8")
            elif metrics['r2'] > 0.6:
                print("✅ Хорошее качество! R² > 0.6")
            elif metrics['r2'] > 0.4:
                print("⚠️  Среднее качество. R² > 0.4")
            else:
                print("❌ Низкое качество. R² < 0.4")
            
            if metrics['mape'] < 3:
                print("🎯 Отличная точность! MAPE < 3%")
            elif metrics['mape'] < 5:
                print("✅ Хорошая точность! MAPE < 5%")
            else:
                print("⚠️  Точность можно улучшить. MAPE > 5%")
            
            print(f"\n🌐 Теперь можно запустить веб-сайт:")
            print(f"   python start_website.py")
            
        else:
            print(f"\n❌ Обучение не удалось")
            
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
