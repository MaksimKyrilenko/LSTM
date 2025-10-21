# -*- coding: utf-8 -*-
"""
Запуск веб-сайта для проверки модели
"""

import os
import sys
import subprocess

def main():
    print("=" * 60)
    print("Запуск веб-сайта для прогнозирования курса валют")
    print("=" * 60)
    
    # Проверяем наличие модели
    model_files = [f for f in os.listdir('models/') if f.endswith('.pth')]
    if not model_files:
        print("ОШИБКА: Модели не найдены в папке models/")
        return
    
    # Ищем последнюю модель
    latest_model = sorted(model_files)[-1]
    print(f"Найдена модель: {latest_model}")
    
    # Проверяем наличие app.py
    if not os.path.exists('app.py'):
        print("ОШИБКА: app.py не найден")
        return
    
    print("\nЗапускаем веб-сайт...")
    print("Сайт будет доступен по адресу: http://localhost:5000")
    print("Нажмите Ctrl+C для остановки")
    print("=" * 60)
    
    try:
        # Запускаем Flask приложение
        subprocess.run([sys.executable, 'app.py'], check=True)
    except KeyboardInterrupt:
        print("\nСайт остановлен")
    except Exception as e:
        print(f"ОШИБКА: {e}")

if __name__ == "__main__":
    main()
