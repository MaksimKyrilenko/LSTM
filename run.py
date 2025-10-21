"""
Быстрый запуск проекта прогнозирования курса валют
"""

import os
import sys
import subprocess

def main():
    """Главное меню"""
    print("🚀 Прогнозирование курса валют с нейросетями")
    print("=" * 50)
    print("Выберите действие:")
    print("1. 🧠 Обучить модель на GPU")
    print("2. 🔮 Сделать прогноз")
    print("3. 🌐 Запустить веб-сайт")
    print("4. 📊 Полный цикл (обучение + прогноз + сайт)")
    print("5. ❌ Выход")
    
    try:
        choice = input("\nВведите номер (1-5): ").strip()
        
        if choice == "1":
            print("\n🧠 Запуск обучения модели...")
            subprocess.run([sys.executable, "train.py"])
            
        elif choice == "2":
            print("\n🔮 Запуск прогнозирования...")
            subprocess.run([sys.executable, "main.py", "--mode", "predict"])
            
        elif choice == "3":
            print("\n🌐 Запуск веб-сайта...")
            subprocess.run([sys.executable, "start_website.py"])
            
        elif choice == "4":
            print("\n📊 Запуск полного цикла...")
            subprocess.run([sys.executable, "main.py", "--mode", "full"])
            
        elif choice == "5":
            print("\n👋 До свидания!")
            return
            
        else:
            print("\n❌ Неверный выбор")
            return
            
    except KeyboardInterrupt:
        print("\n\n👋 До свидания!")
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")

if __name__ == "__main__":
    main()
