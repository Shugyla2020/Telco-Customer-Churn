# Telco Customer Churn Analytics & Prediction
**DTT 3218 «Анализ и интерпретация данных» — тема №4.**  
Муратбекқызы Шұғыла, ИС 24-1к, META University, Алматы, 2026.

## Быстрый показ
1. Распакуйте ZIP целиком в отдельную папку.
2. Откройте report/Telco_Churn_Report.pdf (15 страниц) и presentation/Telco_Churn_Presentation.pptx (12 слайдов).
3. Дважды нажмите dashboard.html — автономный интерактивный дашборд без сервера и интернета. Фильтры и выбор категории графика пересчитывают все KPI. Кнопка экспортирует сегменты CSV.
4. Для прогнозирования запустите Streamlit по инструкции ниже.

## Запуск на Windows (PowerShell)
Из папки Telco_Churn:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Откройте адрес, показанный в терминале (обычно http://localhost:8501). Если активация заблокирована политикой, выполните `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` и `.\.venv\Scripts\python.exe -m streamlit run app.py` без активации.

Для Linux/macOS: `python3 -m venv .venv; source .venv/bin/activate; pip install -r requirements.txt; streamlit run app.py`.

## Воспроизведение расчётов
```bash
python analysis.py
python build_dashboard.py
python verify.py
jupyter notebook Telco_Churn_Analysis.ipynb
```
В Jupyter выберите Python 3, запустите Run All из корня проекта. Notebook содержит код очистки, EDA, статистики и ML с фактическими выводами. GridSearchCV может занимать несколько минут. Для модели joblib используйте версии из requirements.txt. Не загружайте неизвестные joblib-файлы.

## Структура
- data/WA_Fn-UseC_-Telco-Customer-Churn.csv — оригинал Kaggle без изменений.
- data/telco_clean.csv — очищенный набор 7 043 × 24.
- analysis.py, Telco_Churn_Analysis.ipynb — полный воспроизводимый анализ.
- results/ — журнал очистки, словарь полей, статистики, гипотезы, коэффициенты логистической регрессии, CV, split, тестовые прогнозы, метрики и summary.json.
- models/best_model.joblib, schema.json — обученный Gradient Boosting и схема входов.
- app.py — Streamlit (дашборд, прогноз, метрики).
- dashboard.html — независимый дашборд без внешних библиотек.
- powerbi/ — DAX, тема, пошаговая схема; импортировать data/telco_clean.csv.
- charts/ — графики Matplotlib / Seaborn.
- report/ — Word и PDF; presentation/ — PPTX и PDF.
- defense.md — сценарий выступления и вопросы в конце.
- verify.py — автоматическая проверка файла, модели, test ROC-AUC, Streamlit.
- build_dashboard.py, build_report.py, make_notebook.py — скрипты генерации материалов.
- validation.txt — фактически выполненные проверки.

## Источник
Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn  
Прямое получение: https://www.kaggle.com/api/v1/datasets/download/blastchar/telco-customer-churn  
Дата обращения: 17.12.2026. Оригинальный учебный CSV из архива, без генерации/подмены. SHA-256: 88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a.  
Происхождение: учебный набор IBM. Не реальный казахстанский оператор; конкретная валюта и даты в исходном CSV не указаны. Нельзя доказать причинность или качество на будущих данных.

## Ключевые результаты
Churn rate 26,54%; 1 869 ушедших. Gradient Boosting выбран по CV AUC 0,8497; test ROC-AUC 0,8464. Random Forest при пороге 0,50 имеет более высокий Recall 0,7941 и F1 0,6319. Порог 0,50 демонстрационный. Модель не калибрована на реальном операторе.

## Power BI
Нативный PBIX не создан: Power BI Desktop недоступен в среде разработки. Все данные, DAX, структура и инструкция в powerbi/. HTML и Streamlit предоставляют рабочую альтернативу; для выполнения требования по нативному Power BI соберите PBIX в Power BI Desktop на Windows.
