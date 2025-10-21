"""
Конфигурация для проекта прогнозирования курса валют
"""

# Параметры данных
CURRENCY_PAIR = "RUB=X"  # Рубль к доллару
START_DATE = "2020-01-01"
END_DATE = None  # None означает текущую дату

# Параметры модели
MODEL_TYPE = "LSTM"  # LSTM, GRU, Transformer
SEQUENCE_LENGTH = 30  # Количество дней для прогноза
HORIZON = 1  # Прогноз на 1 день вперед

# Параметры обучения (оптимизированы для RTX 4060 Ti 8GB)
EPOCHS = 100
BATCH_SIZE = 32  # Оптимально для 8GB VRAM
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2

# GPU настройки
USE_GPU = True
GPU_MEMORY_FRACTION = 0.8  # Использовать 80% VRAM

# Пути к файлам
DATA_PATH = "data/"
MODEL_PATH = "models/"
RESULTS_PATH = "results/"

# Параметры для загрузки данных
DATA_SOURCE = "yfinance"  # yfinance, csv, api
