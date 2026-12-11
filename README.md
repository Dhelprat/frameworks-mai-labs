# Лабораторные работы 1-5

| Ноутбук | Содержание |
| --- | --- |
| [lab1_knn.ipynb](lab1_knn.ipynb) | KNN |
| [lab2_linear.ipynb](lab2_linear.ipynb) | Логистическая регрессия, МНК и Ridge |
| [lab3_tree.ipynb](lab3_tree.ipynb) | Решающее дерево |
| [lab4_forest.ipynb](lab4_forest.ipynb) | Случайный лес |
| [lab5_boosting.ipynb](lab5_boosting.ipynb) | Градиентный бустинг |
| [summary.ipynb](summary.ipynb) | Сравнение результатов всех пяти работ |

Для классификации и регрессии сравниваются исходные и улучшенные модели sklearn и собственные реализации. Параметры выбираются по CV, итоговое качество оценивается на test.

## Данные и метрики

**Классификация:** [Climate Model Simulation Crashes](https://www.kaggle.com/datasets/pabloruizve/climate-model-simulation-crashes-data-set), файл `data/pop_failures.dat`. По 18 параметрам 540 запусков оценивается риск сбоя климатической симуляции для планирования вычислений. Положительный класс `failure=1` соответствует исходному `outcome=0`.

**Регрессия:** [Delaney Solubility with Descriptors](https://www.kaggle.com/datasets/prashanthbairu/delaney-solubility-with-descriptors), файл `data/delaney_solubility_with_descriptors.csv`. По четырём молекулярным дескрипторам оценивается водная растворимость для предварительного отбора кандидатов. В наборе 1144 записи. Цель - `logS = log10(S / [mol/L])`.

По проверке всех семи вкладок [реестра датасетов](https://docs.google.com/spreadsheets/d/1szg1vYr3MLq8eqCejGbvVOdF7t87slb3h2x8qv2e-So/edit) от 11.12.2026 оба набора указаны только в собственной строке `415!C13:D13`.

Основная метрика классификации - **F1_macro**: оба класса получают равный вес при дисбалансе. Дополнительно рассчитываются F1 и recall сбоев, balanced accuracy, accuracy, ROC-AUC и AP.

Основная метрика регрессии - **RMSE**: крупные ошибки получают больший вес. Дополнительно рассчитываются MAE и R². RMSE и MAE измеряются в logS.

## Запуск

Требуется Python 3.10. Команды выполняются из корня проекта.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name python3 --display-name "Python 3"
python run_all.py
```

В Windows (cmd) окружение создаётся командой `py -3.10 -m venv .venv`, активируется командой `.venv\Scripts\activate`.

`run_all.py` пересчитывает пять ЛР и сводку, сохраняет выводы в ноутбуках и обновляет 15 CSV в `results/`. Для сводки нужны результаты всех пяти работ.

Отдельный ноутбук запускается так:

```bash
python run_all.py lab1_knn.ipynb
```

Для работы в JupyterLab:

```bash
python -m pip install jupyterlab
python -m jupyterlab
```

В JupyterLab выбирается ядро `Python 3`, ячейки выполняются сверху вниз.
