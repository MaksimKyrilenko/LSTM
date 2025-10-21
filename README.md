# 🚀 LSTM Currency Prediction Model

Нейросетевая модель для прогнозирования курса рубля к доллару с веб-интерфейсом.

## 📊 Результаты модели

- **R² = 0.65** (хорошее качество)
- **MAPE = 4.47%** (отличная точность)
- **Реалистичные прогнозы** (70-120 RUB за 1 USD)

## 🏗️ Архитектура проекта

```
Darts/
├── 📁 data/                    # Данные
│   ├── currency_data_2014_processed.csv
│   └── training_config_2014.json
├── 📁 models/                  # Обученные модели
├── 📁 templates/               # HTML шаблоны
│   └── index.html
├── 📁 static/                  # CSS/JS файлы
├── 📁 results/                 # Результаты и графики
├── 🐍 app.py                   # Flask веб-приложение
├── 🐍 main.py                  # Главный скрипт
├── 🐍 run.py                   # Быстрый запуск
├── 🐍 model.py                 # Архитектура LSTM
├── 🐍 predictor.py             # Прогнозирование
├── 🐍 data_loader.py           # Загрузка данных
├── 🐍 train_compatible_model.py # Обучение модели
├── 🐍 train.py                 # Универсальное обучение
├── 🐍 create_dataset_2014_simple.py # Создание датасета
└── 📄 requirements.txt        # Зависимости
```

## 🚀 Быстрый старт

### 1. Установка зависимостей
```bash
pip install -r requirements.txt
```

### 2. Создание датасета
```bash
python create_dataset_2014_simple.py
```

### 3. Обучение модели
```bash
python train_compatible_model.py
```

### 4. Переименование модели для сайта
```bash
# После обучения выполните команды, которые покажет скрипт
copy "models\COMPATIBLE_LSTM_2014_XXXXXXXX_XXXXXX.pth" "models\CORRECT_COMPATIBLE_LSTM_2014_XXXXXXXX_XXXXXX.pth"
copy "models\COMPATIBLE_LSTM_2014_XXXXXXXX_XXXXXX_scaler.pkl" "models\CORRECT_COMPATIBLE_LSTM_2014_XXXXXXXX_XXXXXX_scaler.pkl"
```

### 5. Запуск веб-сайта
```bash
python start_website_simple.py
```

### 6. Открыть в браузере
Перейдите по адресу: **http://localhost:5000**

## 🎯 Альтернативные способы запуска

### Универсальное обучение
```bash
python train.py
```

### Быстрый запуск
```bash
python run.py
```

## 🧠 Технические детали

### Архитектура модели
- **Тип:** LSTM (Long Short-Term Memory)
- **Слои:** 3 LSTM слоя + 3 полносвязных слоя
- **Входные данные:** 6 признаков (Close, SMA, RSI, MACD, Volatility)
- **Окно:** 60 дней
- **Dropout:** 0.3

### Данные
- **Период:** 2014-2025 (11 лет)
- **Записей:** 3025
- **Признаки:** Технические индикаторы (SMA, EMA, RSI, MACD, Bollinger Bands)

### Обучение
- **Оптимизатор:** Adam
- **Learning Rate:** 0.0005
- **Batch Size:** 16
- **Early Stopping:** patience=60
- **Устройство:** GPU (RTX 4060 Ti 8GB)

## 📈 Метрики качества

| Метрика | Значение | Оценка |
|---------|----------|--------|
| **R²** | 0.65 | ✅ Хорошее качество |
| **MAPE** | 4.47% | ✅ Отличная точность |
| **RMSE** | 5.46 RUB | ✅ Приемлемо |
| **MAE** | 4.22 RUB | ✅ Хорошо |

## 🌐 Веб-интерфейс

- **Flask** веб-приложение
- **Одностраничный интерфейс**
- **Прогноз в реальном времени**
- **Метрики качества**
- **Статус модели**

## 🔧 Требования

- Python 3.8+
- PyTorch
- Flask
- scikit-learn
- pandas
- numpy
- yfinance

## 📝 Лицензия

MIT License

## 👨‍💻 Автор

MaksimKyrilenko

## 🔗 Ссылки

- [GitHub Repository](https://github.com/MaksimKyrilenko/LSTM.git)
- [Model Results](results/)

---

**Примечание:** Для получения лучших результатов рекомендуется использовать GPU для обучения модели.