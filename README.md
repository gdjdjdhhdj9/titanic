# titanic

Проект для педсказания выживаемости на титанике на основе табличных данных


## Ключевые особенности

Classic ML: Использование библиотеки `scikit-learn` для построения базовых моделей (Random Forest, Gradient Boosting и др.).
Deep Learning: Полносвязная нейронная сеть, реализованная на фреймворке `PyTorch`.


## Стек технологий

Язык программирования:Python 3.14.3
Классический ML: `scikit-learn`, `pandas`, `numpy`
Глубокое обучение: `torch` (PyTorch)


## Инструкция по установке и запуску

### Установка зависимостей
pip install -r requirements.txt

### Выбор и запуск модели

python3 main.py # В зависимости от того, что мы хотим использоавть ml или nn необходимо в config.py ml_status и nn_status указать что мы хотим сделать(train, predict или grid(для ml))


## Финальные результаты
Метрика - Accuaracy

# ML - на grid лучшая модель Catboost с результатом accuracy 0.85, на train  - 0.82

# NN - Финальная точность на тестовом наборе: 0.8556, loss = 0.4064



## Структура проекта

1. data - Папка с наборами данных (train.csv, test.csv) и выводами.

2. models - Папка с лучшими моделями (ml, nn).

3. notebooks - Папка с Jupyter-ноутбуками

4. config.py - Конфигурационный файл (пути к файлам, гиперпараметры)

5. feature_engineering.py - Создание новых признаков , генерация фичей

6. preprocessing.py - препроцессор(где происходит кодирование данных и тд)

7. models_list.py - Список конфигураций классических моделей ML
   
8. grid.py - 

9. save_best_ml_params.py - 

10. train_ml.py - Скрипт для обучения классического ML (scikit-learn)

11. predict_ml.py -  

12. main.py - Основной файл для запуска обучения и инференса классического ML и DL

13. nn_data_preparation.py - Подготовка датасетов и DataLoader для PyTorch

14. nn_model.py - Архитектура полносвязной нейронной сети

15. train_nn.py - Скрипт для обучения нейросети

16. predict_nn.py -   

17. requirements.txt - Список внешних зависимостей проекта

18. README.md - Документация проекта


