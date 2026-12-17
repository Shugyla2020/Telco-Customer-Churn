# Power BI: Telco Customer Churn
Готовые материалы для переноса в Power BI Desktop (Windows). Нативный PBIX не создан: Power BI Desktop недоступен в Linux. Самостоятельный рабочий дашборд dashboard.html и Streamlit app.py входят в проект.

## Импорт
1. Распакуйте проект; откройте Power BI Desktop → Получить данные → Текст/CSV → data/telco_clean.csv (UTF-8, разделитель запятая).
2. В Power Query установите customerID, Contract, InternetService, TechSupport, Churn, TenureBand, ChargeBand как Text; tenure, SeniorCitizen, ChurnFlag как Whole Number; MonthlyCharges и TotalCharges как Decimal Number (используйте локаль English (United States) для точки). Нажмите Close & Apply. Переименуйте таблицу в Telco.
3. View → Themes → Browse for themes → THEME.json. Создайте каждую меру из DAX_measures.txt через Modeling → New measure.
4. Canvas 16:9. Заголовок «Telco Customer Churn Analytics». Верхняя панель: cards Клиенты, Ушли, Churn Rate, Средняя ежемесячная оплата. Формат процента: 1 знак.
5. Clustered bar charts (Axis: Contract/InternetService/TechSupport/TenureBand, Values: Churn Rate; Tooltips: Клиенты, Ушли, Средняя ежемесячная оплата). Отдельный stacked column: Contract на оси, Churn в легенде, Клиенты в Values.
6. Matrix: Rows Contract / TenureBand; Values Клиенты, Ушли, Churn Rate, Средняя ежемесячная оплата; условное форматирование красным для высокого Churn Rate.
7. Слайсеры Contract, InternetService, TechSupport, TenureBand, PaymentMethod; MonthlyCharges (Between). Format → Edit interactions → фильтрация всех карточек и графиков (проверьте).
8. Проверьте итоговые значения по results/summary.json, отфильтруйте Month-to-month и сравните с results/segment_Contract.csv. Сохраните Telco_Churn.pbix.
9. Вторая страница (по желанию): клиентская сегментация и распределение оплаты, таблица customerID, tenure, Contract, MonthlyCharges, Churn.
