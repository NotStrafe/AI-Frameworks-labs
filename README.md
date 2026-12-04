# Лабораторные работы по ИИ-фреймворкам

В каждой работе решаем две задачи. По данным Kepler отличаем подтверждённые экзопланеты от ложных сигналов. По данным Sulfur оцениваем концентрацию сероводорода. Сравниваем модели из scikit-learn со своими реализациями на NumPy до и после подбора настроек.

1. [Метод ближайших соседей (KNN)](notebooks/lab_01_knn.ipynb)
2. [Логистическая и линейная регрессии](notebooks/lab_02_regressions.ipynb)
3. [Решающее дерево](notebooks/lab_03_decision_tree.ipynb)
4. [Случайный лес](notebooks/lab_04_random_forest.ipynb)
5. [Градиентный бустинг](notebooks/lab_05_gradient_boosting.ipynb)

Результаты всех пяти работ собраны в [итоговом ноутбуке](notebooks/lab_06_summary.ipynb).

## Датасеты

- **Kepler Exoplanet Search Results.** Используем характеристики транзита и звезды. Все наблюдения одной звезды попадают в одну выборку. Качество классификации оцениваем по F1 macro. [Датасет на Kaggle](https://www.kaggle.com/datasets/nasa/kepler-exoplanet-search-results) · [Описание столбцов NASA](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html)
- **Sulfur.** Используем показания пяти датчиков расхода газа и воздуха. Последние 20 % записей оставляем для теста. Основная метрика — средняя абсолютная ошибка (MAE). [Датасет на OpenML](https://www.openml.org/search?type=data&sort=runs&id=23515&status=active) · [Копия данных на Zenodo](https://zenodo.org/records/8322236)

## Как запустить

Для запуска нужен Python 3.14. Выполни команды из корня проекта.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m labs.data
jupyter lab
```

Запусти ноутбуки по порядку. Первые пять сохранят метрики в папку `results/`, а шестой прочитает их и сравнит алгоритмы. Если скачиваешь датасеты вручную, положи `cumulative.csv` и `sulfur.arff` в папку `data/`.

Все работы можно также выполнить одной командой из корня проекта после загрузки данных.

```bash
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=900 notebooks/lab_*.ipynb
```
