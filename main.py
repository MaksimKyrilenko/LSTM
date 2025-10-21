"""
Основной скрипт для прогнозирования курса рубля к доллару
"""

import argparse
import os
import sys
from datetime import datetime
from typing import Optional

from config import *
from data_loader import CurrencyDataLoader
from trainer import ModelTrainer
from predictor import CurrencyForecaster
from visualizer import ResultsVisualizer


def train_model(model_type: str = MODEL_TYPE, epochs: int = EPOCHS, 
                batch_size: int = BATCH_SIZE, learning_rate: float = LEARNING_RATE,
                show_plots: bool = False, minimal: bool = True):
    """Обучает модель прогнозирования"""
    print("=" * 60)
    print("ОБУЧЕНИЕ МОДЕЛИ ПРОГНОЗИРОВАНИЯ КУРСА ВАЛЮТ")
    print("=" * 60)
    
    # Используем универсальное обучение
    from train import UniversalTrainer
    
    trainer = UniversalTrainer()
    result = trainer.train_universal_model(
        model_type=model_type,
        years_back=2,  # Используем последние 2 года
        custom_config={
            'epochs': epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate
        }
    )
    
    if result:
        predictor, metrics = result
        return predictor
    else:
        print("❌ Ошибка обучения")
        return None


def make_prediction(model_path: Optional[str] = None, simple_output: bool = True):
    """Делает прогноз курса на завтра"""
    print("=" * 60)
    print("ПРОГНОЗ КУРСА РУБЛЯ К ДОЛЛАРУ НА ЗАВТРА")
    print("=" * 60)
    
    # Создаем прогнозировщик
    forecaster = CurrencyForecaster()
    
    # Загружаем модель
    if model_path is None:
        # Ищем последнюю обученную модель
        model_files = [f for f in os.listdir(MODEL_PATH) if f.endswith('.pth')]
        if not model_files:
            print("Обученные модели не найдены. Сначала обучите модель.")
            return None
        
        model_path = os.path.join(MODEL_PATH, sorted(model_files)[-1])
        print(f"Используем модель: {model_path}")
    
    forecaster.load_trained_model(model_path)
    
    # Делаем прогноз
    prediction = forecaster.predict_tomorrow()
    
    # Выводим результат (одна строка по умолчанию)
    print(forecaster.get_prediction_summary(simple=simple_output, result=prediction))
    
    # Краткая оценка в терминал
    accuracy = forecaster.get_historical_accuracy()
    
    if 'error' in accuracy:
        print(f"Оценка точности: {accuracy['error']}")
    else:
        mape_val = accuracy.get('mape', 0)
        rmse_val = accuracy.get('rmse', 0)
        
        if isinstance(mape_val, (int, float)) and isinstance(rmse_val, (int, float)):
            print(f"Оценка точности (MAPE, RMSE): {mape_val:.2f}% / {rmse_val:.4f}")
        else:
            print("Оценка точности: данные недоступны")
    
    # Сохраняем прогноз
    forecaster.save_prediction(prediction)
    
    return prediction, accuracy


def visualize_data(days: int = 365):
    """Создает визуализации данных"""
    print("=" * 60)
    print("СОЗДАНИЕ ВИЗУАЛИЗАЦИЙ")
    print("=" * 60)
    
    visualizer = ResultsVisualizer()
    
    # График истории цен
    visualizer.plot_price_history(days=days, save_path='price_history.png')
    
    # График технических индикаторов
    visualizer.plot_technical_indicators(days=90, save_path='technical_indicators.png')
    
    # Интерактивная панель
    visualizer.create_interactive_dashboard(days=days)
    
    print("Визуализации сохранены в папке results/")


def create_report(prediction: dict, accuracy: dict):
    """Создает отчет о прогнозе"""
    print("=" * 60)
    print("СОЗДАНИЕ ОТЧЕТА")
    print("=" * 60)
    
    visualizer = ResultsVisualizer()
    report_path = visualizer.create_prediction_report(prediction, accuracy)
    
    print(f"Отчет создан: {report_path}")
    return report_path


def main():
    """Основная функция"""
    parser = argparse.ArgumentParser(description='Прогнозирование курса рубля к доллару')
    parser.add_argument('--mode', choices=['train', 'predict', 'visualize', 'full'], 
                       default='full', help='Режим работы')
    parser.add_argument('--model', type=str, help='Путь к обученной модели')
    parser.add_argument('--model-type', choices=['LSTM', 'GRU', 'Transformer'], 
                       default=MODEL_TYPE, help='Тип модели')
    parser.add_argument('--epochs', type=int, default=EPOCHS, help='Количество эпох')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE, help='Размер батча')
    parser.add_argument('--learning-rate', type=float, default=LEARNING_RATE, help='Скорость обучения')
    parser.add_argument('--days', type=int, default=365, help='Количество дней для визуализации')
    parser.add_argument('--no-plots', action='store_true', help='Не показывать окна с графиками (только сохранять)')
    parser.add_argument('--minimal', action='store_true', help='Минимальный вывод без визуализаций и лишних деталей')
    
    args = parser.parse_args()
    
    # Создаем необходимые директории
    os.makedirs(DATA_PATH, exist_ok=True)
    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(RESULTS_PATH, exist_ok=True)
    
    try:
        if args.mode == 'train':
            print("Режим: Обучение модели")
            train_model(
                model_type=args.model_type,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                show_plots=not args.no_plots,
                minimal=args.minimal or True
            )
            
        elif args.mode == 'predict':
            print("Режим: Прогнозирование")
            prediction, accuracy = make_prediction(args.model)
            if prediction:
                create_report(prediction, accuracy)
                
        elif args.mode == 'visualize':
            print("Режим: Визуализация")
            visualize_data(args.days)
            
        elif args.mode == 'full':
            print("Режим: Полный цикл")
            
            # 1. Обучаем модель
            print("\n1. Обучение модели...")
            predictor = train_model(
                model_type=args.model_type,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                show_plots=not args.no_plots,
                minimal=args.minimal or True
            )
            
            # 2. Делаем прогноз
            print("\n2. Прогнозирование...")
            prediction, accuracy = make_prediction(simple_output=True)
            
            # 3. Создаем визуализации
            print("\n3. Создание визуализаций...")
            visualize_data(args.days)
            
            # 4. Создаем отчет
            if prediction:
                print("\n4. Создание отчета...")
                create_report(prediction, accuracy)
        
        print("\n" + "=" * 60)
        print("РАБОТА ЗАВЕРШЕНА УСПЕШНО!")
        print("=" * 60)
        print(f"Результаты сохранены в папке: {RESULTS_PATH}")
        print(f"Модели сохранены в папке: {MODEL_PATH}")
        print(f"Данные сохранены в папке: {DATA_PATH}")
        
    except Exception as e:
        print(f"\nОшибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
