"""
Модуль для визуализации результатов прогнозирования
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from typing import Dict, Any, List, Optional

from data_loader import CurrencyDataLoader
from config import *


class ResultsVisualizer:
    """Класс для визуализации результатов прогнозирования"""
    
    def __init__(self):
        self.data_loader = CurrencyDataLoader()
        
    def plot_price_history(self, days: int = 365, save_path: str = None):
        """Строит график истории цен"""
        print(f"Строим график истории цен за последние {days} дней...")
        
        # Загружаем данные
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
        
        data = self.data_loader.load_data(start_date=start_date, end_date=end_date)
        if data is None:
            print("Не удалось загрузить данные для визуализации")
            return
        
        # Создаем график
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # График цены закрытия
        axes[0, 0].plot(data.index, data['Close'], linewidth=1, alpha=0.8)
        axes[0, 0].set_title('Курс рубля к доллару')
        axes[0, 0].set_ylabel('Цена (руб/долл)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # График объема торгов
        axes[0, 1].bar(data.index, data['Volume'], alpha=0.7, width=1)
        axes[0, 1].set_title('Объем торгов')
        axes[0, 1].set_ylabel('Объем')
        axes[0, 1].grid(True, alpha=0.3)
        
        # График волатильности (скользящее стандартное отклонение)
        volatility = data['Close'].rolling(window=20).std()
        axes[1, 0].plot(data.index, volatility, color='red', alpha=0.7)
        axes[1, 0].set_title('Волатильность (20 дней)')
        axes[1, 0].set_ylabel('Стандартное отклонение')
        axes[1, 0].grid(True, alpha=0.3)
        
        # График изменений цены
        price_changes = data['Close'].pct_change() * 100
        axes[1, 1].plot(data.index, price_changes, alpha=0.7, color='green')
        axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[1, 1].set_title('Дневные изменения цены')
        axes[1, 1].set_ylabel('Изменение (%)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(RESULTS_PATH, exist_ok=True)
            plt.savefig(os.path.join(RESULTS_PATH, save_path), dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_technical_indicators(self, days: int = 90, save_path: str = None):
        """Строит график технических индикаторов"""
        print(f"Строим график технических индикаторов за последние {days} дней...")
        
        # Загружаем данные
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
        
        data = self.data_loader.load_data(start_date=start_date, end_date=end_date)
        if data is None:
            print("Не удалось загрузить данные для визуализации")
            return
        
        # Подготавливаем данные с техническими индикаторами
        processed_data = self.data_loader.prepare_features(data)
        
        # Создаем график
        fig, axes = plt.subplots(3, 1, figsize=(15, 12))
        
        # График цены с скользящими средними
        axes[0].plot(processed_data.index, processed_data['close'], label='Цена закрытия', linewidth=1)
        axes[0].plot(processed_data.index, processed_data['sma_5'], label='SMA 5', alpha=0.7)
        axes[0].plot(processed_data.index, processed_data['sma_20'], label='SMA 20', alpha=0.7)
        axes[0].set_title('Цена и скользящие средние')
        axes[0].set_ylabel('Цена (руб/долл)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # График RSI
        axes[1].plot(processed_data.index, processed_data['rsi'], color='purple', linewidth=1)
        axes[1].axhline(y=70, color='red', linestyle='--', alpha=0.7, label='Перекупленность')
        axes[1].axhline(y=30, color='green', linestyle='--', alpha=0.7, label='Перепроданность')
        axes[1].set_title('RSI (Relative Strength Index)')
        axes[1].set_ylabel('RSI')
        axes[1].set_ylim(0, 100)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # График MACD
        axes[2].plot(processed_data.index, processed_data['macd'], label='MACD', linewidth=1)
        axes[2].plot(processed_data.index, processed_data['macd_signal'], label='Signal', linewidth=1)
        axes[2].bar(processed_data.index, processed_data['macd_histogram'], label='Histogram', alpha=0.7)
        axes[2].set_title('MACD')
        axes[2].set_ylabel('MACD')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(RESULTS_PATH, exist_ok=True)
            plt.savefig(os.path.join(RESULTS_PATH, save_path), dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_prediction_analysis(self, predictions: np.ndarray, actual: np.ndarray, 
                                dates: List[datetime] = None, save_path: str = None):
        """Строит анализ прогнозов vs реальных значений"""
        print("Строим анализ прогнозов...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # График прогнозов vs реальных значений
        axes[0, 0].scatter(actual, predictions, alpha=0.6, s=20)
        min_val = min(actual.min(), predictions.min())
        max_val = max(actual.max(), predictions.max())
        axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        axes[0, 0].set_xlabel('Реальные значения')
        axes[0, 0].set_ylabel('Прогнозы')
        axes[0, 0].set_title('Прогнозы vs Реальные значения')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Временной ряд
        if dates is not None:
            axes[0, 1].plot(dates, actual, label='Реальные значения', alpha=0.7)
            axes[0, 1].plot(dates, predictions, label='Прогнозы', alpha=0.7)
        else:
            axes[0, 1].plot(actual, label='Реальные значения', alpha=0.7)
            axes[0, 1].plot(predictions, label='Прогнозы', alpha=0.7)
        axes[0, 1].set_title('Временной ряд')
        axes[0, 1].set_ylabel('Значение')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Распределение ошибок
        errors = actual - predictions.flatten()
        axes[1, 0].hist(errors, bins=30, alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('Распределение ошибок')
        axes[1, 0].set_xlabel('Ошибка')
        axes[1, 0].set_ylabel('Частота')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(errors, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q Plot ошибок')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(RESULTS_PATH, exist_ok=True)
            plt.savefig(os.path.join(RESULTS_PATH, save_path), dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_interactive_dashboard(self, days: int = 365):
        """Создает интерактивную панель с помощью Plotly"""
        print(f"Создаем интерактивную панель за последние {days} дней...")
        
        # Загружаем данные
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
        
        data = self.data_loader.load_data(start_date=start_date, end_date=end_date)
        if data is None:
            print("Не удалось загрузить данные для визуализации")
            return
        
        # Подготавливаем данные
        processed_data = self.data_loader.prepare_features(data)
        
        # Создаем subplots
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=('Курс рубля к доллару', 'RSI', 'MACD', 'Объем торгов'),
            vertical_spacing=0.08
        )
        
        # График цены
        fig.add_trace(
            go.Scatter(x=processed_data.index, y=processed_data['close'], 
                      name='Цена закрытия', line=dict(color='blue')),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=processed_data.index, y=processed_data['sma_5'], 
                      name='SMA 5', line=dict(color='orange', dash='dash')),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=processed_data.index, y=processed_data['sma_20'], 
                      name='SMA 20', line=dict(color='red', dash='dash')),
            row=1, col=1
        )
        
        # RSI
        fig.add_trace(
            go.Scatter(x=processed_data.index, y=processed_data['rsi'], 
                      name='RSI', line=dict(color='purple')),
            row=2, col=1
        )
        
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
        
        # MACD
        fig.add_trace(
            go.Scatter(x=processed_data.index, y=processed_data['macd'], 
                      name='MACD', line=dict(color='blue')),
            row=3, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=processed_data.index, y=processed_data['macd_signal'], 
                      name='Signal', line=dict(color='red')),
            row=3, col=1
        )
        
        fig.add_trace(
            go.Bar(x=processed_data.index, y=processed_data['macd_histogram'], 
                  name='Histogram', marker_color='gray'),
            row=3, col=1
        )
        
        # Объем торгов
        fig.add_trace(
            go.Bar(x=data.index, y=data['Volume'], 
                  name='Объем', marker_color='lightblue'),
            row=4, col=1
        )
        
        # Обновляем layout
        fig.update_layout(
            height=1200,
            title_text="Интерактивная панель курса рубля к доллару",
            showlegend=True
        )
        
        # Обновляем оси
        fig.update_xaxes(title_text="Дата", row=4, col=1)
        fig.update_yaxes(title_text="Цена (руб/долл)", row=1, col=1)
        fig.update_yaxes(title_text="RSI", row=2, col=1)
        fig.update_yaxes(title_text="MACD", row=3, col=1)
        fig.update_yaxes(title_text="Объем", row=4, col=1)
        
        # Сохраняем как HTML
        os.makedirs(RESULTS_PATH, exist_ok=True)
        html_path = os.path.join(RESULTS_PATH, 'interactive_dashboard.html')
        fig.write_html(html_path)
        print(f"Интерактивная панель сохранена в {html_path}")
        
        return fig
    
    def plot_model_comparison(self, results: Dict[str, Dict[str, float]], save_path: str = None):
        """Строит сравнение различных моделей"""
        print("Строим сравнение моделей...")
        
        models = list(results.keys())
        metrics = ['mse', 'mae', 'rmse', 'r2', 'mape']
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            values = [results[model].get(metric, 0) for model in models]
            
            bars = axes[i].bar(models, values, alpha=0.7)
            axes[i].set_title(f'{metric.upper()}')
            axes[i].set_ylabel('Значение')
            axes[i].tick_params(axis='x', rotation=45)
            
            # Добавляем значения на столбцы
            for bar, value in zip(bars, values):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                           f'{value:.4f}', ha='center', va='bottom')
        
        # Удаляем последний subplot если он не используется
        if len(metrics) < len(axes):
            fig.delaxes(axes[-1])
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(RESULTS_PATH, exist_ok=True)
            plt.savefig(os.path.join(RESULTS_PATH, save_path), dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_prediction_report(self, prediction_result: Dict[str, Any], 
                               historical_accuracy: Dict[str, float] = None):
        """Создает отчет о прогнозе"""
        print("Создаем отчет о прогнозе...")
        
        # Создаем HTML отчет
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Отчет о прогнозе курса валют</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; }}
                .metric {{ display: inline-block; margin: 10px; padding: 10px; background-color: #e8f4f8; border-radius: 5px; }}
                .prediction {{ background-color: #d4edda; padding: 15px; border-radius: 5px; }}
                .accuracy {{ background-color: #fff3cd; padding: 15px; border-radius: 5px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Отчет о прогнозе курса рубля к доллару</h1>
                <p>Дата создания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
            
            <div class="section">
                <h2>Прогноз на завтра</h2>
                <div class="prediction">
                    <p><strong>Дата прогноза:</strong> {prediction_result['prediction_date']}</p>
                    <p><strong>Целевая дата:</strong> {prediction_result['target_date']}</p>
                    <p><strong>Модель:</strong> {prediction_result['model_type']}</p>
                    <p><strong>Текущий курс:</strong> {prediction_result.get('current_price', 'N/A'):.4f} руб/долл</p>
                    <p><strong>Прогнозируемый курс:</strong> {prediction_result['predicted_price']:.4f} руб/долл</p>
        """
        
        if prediction_result.get('predicted_change') is not None:
            direction = "рост" if prediction_result['predicted_change'] > 0 else "падение"
            html_content += f"""
                    <p><strong>Изменение:</strong> {prediction_result['predicted_change']:+.4f} руб/долл ({prediction_result['predicted_change_percent']:+.2f}%)</p>
                    <p><strong>Направление:</strong> {direction}</p>
            """
        
        html_content += f"""
                    <p><strong>Уверенность модели:</strong> {prediction_result['confidence']:.1%}</p>
                </div>
            </div>
        """
        
        if historical_accuracy:
            html_content += f"""
            <div class="section">
                <h2>Историческая точность модели</h2>
                <div class="accuracy">
                    <div class="metric">
                        <strong>MSE:</strong> {historical_accuracy.get('mse', 'N/A'):.6f}
                    </div>
                    <div class="metric">
                        <strong>MAE:</strong> {historical_accuracy.get('mae', 'N/A'):.6f}
                    </div>
                    <div class="metric">
                        <strong>RMSE:</strong> {historical_accuracy.get('rmse', 'N/A'):.6f}
                    </div>
                    <div class="metric">
                        <strong>R²:</strong> {historical_accuracy.get('r2', 'N/A'):.4f}
                    </div>
                    <div class="metric">
                        <strong>MAPE:</strong> {historical_accuracy.get('mape', 'N/A'):.2f}%
                    </div>
                    <div class="metric">
                        <strong>Образцов для тестирования:</strong> {historical_accuracy.get('samples_tested', 'N/A')}
                    </div>
                </div>
            </div>
            """
        
        html_content += """
        </body>
        </html>
        """
        
        # Сохраняем отчет
        os.makedirs(RESULTS_PATH, exist_ok=True)
        report_path = os.path.join(RESULTS_PATH, f"prediction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html")
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"Отчет сохранен в {report_path}")
        return report_path
