"""
Простой веб-сайт для прогнозирования курса рубля к доллару
"""

from flask import Flask, render_template, jsonify, request
import os
import json
from datetime import datetime
from predictor import CurrencyForecaster

app = Flask(__name__)

# Глобальная переменная для прогнозировщика
forecaster = None

def load_model():
    """Загружает последнюю обученную модель"""
    global forecaster
    
    try:
        # Ищем последнюю модель (приоритет CORRECT моделям)
        model_files = [f for f in os.listdir('models/') if f.endswith('.pth')]
        if not model_files:
            return False, "Модели не найдены"
        
        # Приоритет CORRECT моделям
        correct_models = [f for f in model_files if f.startswith('CORRECT_')]
        if correct_models:
            model_path = os.path.join('models/', sorted(correct_models)[-1])
            print(f"✅ Найдена CORRECT модель: {os.path.basename(model_path)}")
        else:
            model_path = os.path.join('models/', sorted(model_files)[-1])
            print(f"⚠️  Используем последнюю модель: {os.path.basename(model_path)}")
        
        print(f"🔍 Загружаем модель: {os.path.basename(model_path)}")
        
        # Создаем прогнозировщик
        forecaster = CurrencyForecaster()
        forecaster.load_trained_model(model_path)
        
        return True, f"Модель загружена: {os.path.basename(model_path)}"
        
    except Exception as e:
        return False, f"Ошибка загрузки модели: {str(e)}"

@app.route('/')
def index():
    """Главная страница"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API для прогнозирования"""
    try:
        if forecaster is None:
            success, message = load_model()
            if not success:
                return jsonify({
                    'success': False,
                    'error': message
                })
        
        # Делаем прогноз
        result = forecaster.predict_tomorrow()
        
        # Форматируем результат
        prediction_text = f"Прогноз на {result['target_date']}: 1 USD = {result['predicted_price']:.2f} RUB"
        
        # Получаем оценку точности
        accuracy = forecaster.get_historical_accuracy()
        accuracy_text = ""
        if 'error' not in accuracy:
            mape = accuracy.get('mape', 0)
            rmse = accuracy.get('rmse', 0)
            if isinstance(mape, (int, float)) and isinstance(rmse, (int, float)):
                accuracy_text = f"Точность: {mape:.1f}% (RMSE: {rmse:.2f})"
        else:
            accuracy_text = "Оценка точности недоступна"
        
        return jsonify({
            'success': True,
            'prediction': prediction_text,
            'accuracy': accuracy_text,
            'confidence': f"{result['confidence']:.1%}",
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f"Ошибка прогнозирования: {str(e)}"
        })

@app.route('/status')
def status():
    """Проверка статуса модели"""
    try:
        success, message = load_model()
        return jsonify({
            'model_loaded': success,
            'message': message
        })
    except Exception as e:
        return jsonify({
            'model_loaded': False,
            'message': f"Ошибка: {str(e)}"
        })

if __name__ == '__main__':
    # Создаем необходимые папки
    os.makedirs('models', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    # Загружаем модель при запуске
    print("🚀 Запуск веб-сайта для прогнозирования курса валют")
    print("=" * 50)
    
    success, message = load_model()
    if success:
        print(f"✅ {message}")
    else:
        print(f"❌ {message}")
        print("💡 Сначала обучите модель: python main.py --mode train")
    
    print("\n🌐 Сайт доступен по адресу: http://localhost:5000")
    print("📱 Нажмите Ctrl+C для остановки")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
