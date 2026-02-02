# Рекомендательная система книг

Прототип книжного рекомендательного сервиса на основе датасета Goodbooks-10k.

## Структура проекта

```
recsys-hw1/
├── data/                    # данные
│   ├── ratings.csv
│   ├── books.csv
│   ├── tags.csv
│   └── book_tags.csv
├── models/                  # Модели 
│   ├── popularity_model.py  # Неперсонализированная модель
│   ├── content_model.py     # Контентная модель (TF-IDF)
│   ├── item_based_cf.py     # Item-Based Collaborative Filtering
│   └── svd_model.py         # SVD (библиотека Surprise)
├── results/                 # Результаты и метрики
├── main_notebook.ipynb      # Основной ноутбук с EDA и экспериментами
├── pipeline.py              # Сквозной пайплайн
└── README.md
```

### Сквозной пайплайн (pipeline.py)

```bash
# Полный запуск с оценкой качества
python pipeline.py --evaluate

# Запуск на других данных
python pipeline.py --data_dir new_data/ --evaluate

# Рекомендации для конкретного пользователя
python pipeline.py --user_id 42 --k 10

# С сохранением результатов в другую папку
python pipeline.py --output_dir results/ --evaluate --max_users 200
```

## Сессионная часть

В сессионной части реализованы:
- Расширенные признаки (user/item features)
- Генерация кандидатов с фильтрацией прочитанного
- Сегментация пользователей (new/medium/active)
- Простой нейросетевой ранжировщик (MLP)
