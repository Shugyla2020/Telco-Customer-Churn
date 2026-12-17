from pathlib import Path
import ast,nbformat as n
from nbclient import NotebookClient
root=Path(__file__).resolve().parent
src=(root/'analysis.py').read_text()
lines=src.splitlines()
tree=ast.parse(src)
funcs={v.name:'\n'.join(lines[v.lineno-1:v.end_lineno]) for v in tree.body if isinstance(v,ast.FunctionDef)}
setup='\n'.join(lines[:next(v.lineno for v in tree.body if isinstance(v,ast.FunctionDef))-1]).replace('ROOT=Path(__file__).resolve().parent','ROOT=Path.cwd()')
nb=n.v4.new_notebook()
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'telco-project'},'language_info':{'name':'python'}}
def md(s):nb.cells.append(n.v4.new_markdown_cell(s))
def code(s):nb.cells.append(n.v4.new_code_cell(s))
md('# Telco Customer Churn Analytics & Prediction\n**Муратбекқызы Шұғыла, ИС 24-1к · META University, DTT 3218 · Алматы, 2026**\n\nЦель: исследовать факторы, связанные с оттоком, и построить классификатор. Источник: [Kaggle, blastchar](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), оригинальный CSV в data/. Учебная выборка IBM, не производственные данные.\n\nВопросы: связь оттока с договором, стоимостью, стажем, видом интернета, поддержкой и оплатой. H0: отсутствие соответствующей связи или различий распределений. H1–H6: наличие связи/различий.')
code(setup+'\nfrom IPython.display import display, Image\n'+funcs['savefig'])
md('## 1. Предобработка\nПроверка размера, дубликатов, типов, пропусков. Пустой TotalCharges при нулевом стаже заменяем нулём; сохраняем все строки. Категории кодируем только внутри ML Pipeline, исключая ID и производные от цели.')
code(funcs['clean']+'\nd, quality=clean()\nprint(quality)\ndisplay(d.head(),pd.read_csv(RES/"data_dictionary.csv"),pd.read_csv(RES/"cleaning_log.csv"))')
md('## 2. EDA\nДоли по сегментам рассчитываются внутри группы. IQR = Q3−Q1; границы Q1−1.5IQR и Q3+1.5IQR. Наблюдение за пределами не обязательно ошибка.')
code(funcs['segment']+'\n'+funcs['eda']+'\ne=eda(d)\ndisplay(d[NUM].describe(),pd.read_csv(RES/"outliers.csv"))\nfor f in sorted(CHART.glob("0*.png")): display(Image(filename=str(f)))')
md('**Выводы:** 26.54% ушли; помесячный договор — 42.71%, двухлетний — 2.83%; первые 6 мес. — 52.94%. Средняя оплата ушедших 74.44 против 61.27. У оптоволокна 41.89%, у DSL 18.96%. Без поддержки среди интернет-клиентов — 41.64%, с поддержкой 15.17%. Наибольшая доля по оплате — в диапазоне 65–90. Электронный чек — 45.29%. Глобальные IQR-границы не выявили выбросов; групповые boxplot могут показывать другие границы.')
md('## 3. Статистика\nPearson: r = cov(X,Y)/(sX·sY); Spearman — Pearson по рангам. ChurnFlag бинарен, Pearson с ним — точечно-бисериальная корреляция. χ² = Σ(O−E)²/E; Mann–Whitney сравнивает ранги, не обязательно медианы. Holm контролирует семейную ошибку при шести тестах. Логит: p=1/(1+exp(−Xβ)); OR=exp(β), доверительный интервал Wald = exp(β±1.96SE).')
code(funcs['statistics']+'\ns=statistics(d)\ndisplay(pd.read_csv(RES/"hypothesis_tests.csv"),pd.read_csv(RES/"logistic_inference.csv"))\nfor f in sorted(CHART.glob("1[01]*.png")): display(Image(filename=str(f)))')
md('**Вывод:** все шесть нулевых гипотез отклоняются при α=0.05 после Holm; стаж отрицательно связан с оттоком (r≈−0.352). OR двухлетнего договора ≈0.222 относительно помесячного при фиксированных остальных признаках. Ассоциации не причинные.')
md('## 4. Машинное обучение\nTrain/test 80/20, random_state=42, stratify=y. Внутри train — 5-fold StratifiedKFold, подбор по ROC-AUC. Импутация, масштабирование и one-hot обучаются внутри каждого фолда. Test используется только для оценки. Порог 0.5 одинаков.\nAccuracy=(TP+TN)/N; Precision=TP/(TP+FP); Recall=TP/(TP+FN); F1=2PR/(P+R). ROC-AUC оценивает ранжирование, AP — площадь PR в ступенчатой интерполяции.')
code(funcs['machine_learning']+'\nm=machine_learning(d)\ndisplay(pd.read_csv(RES/"model_metrics.csv"),pd.read_csv(RES/"permutation_importance.csv").head(10))\nfor f in sorted(CHART.glob("1[2-6]*.png")): display(Image(filename=str(f)))')
md('**Вывод:** Gradient Boosting выбран по CV ROC-AUC, однако Random Forest при пороге 0.5 имеет более высокий Recall и F1. Перестановочная важность отражает падение ROC-AUC при перемешивании признака, а не причинность. Для применения нужны данные по времени, калибровка, стоимость FN/FP и A/B-тест.')
code('result={"quality":quality,"eda":e,"stats":s,"ml":m}\n(RES/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str),encoding="utf-8")\nprint("Готово, модель:",m["chosen"])')
md('## 5. Применение\nЗапуск: `streamlit run app.py`. dashboard.html работает без Python. Power BI: импорт data/telco_clean.csv, DAX и инструкция в powerbi/. Рекомендации: ранний онбординг, диагностика качества интернета, предложения долгосрочного договора, тестирование кампаний. Не обобщать на Казахстан без валидации.')
path=root/'Telco_Churn_Analysis.ipynb';n.write(nb,path)
# Execute each code cell in a reproducible Python namespace without a TCP kernel.
import contextlib,io,base64,traceback,os
from IPython.display import Image
os.chdir(root)
ns={"__name__":"__notebook__"}
count=0
for cell in nb.cells:
    if cell.cell_type!="code":continue
    count+=1; cell.execution_count=count; out=[]; buffer=io.StringIO()
    def capture(*args):
        for obj in args:
            if isinstance(obj,Image):
                out.append(n.v4.new_output("display_data",data={"image/png":base64.b64encode(obj.data).decode()},metadata={}))
            elif hasattr(obj,"to_html"):
                out.append(n.v4.new_output("display_data",data={"text/html":obj.to_html(),"text/plain":str(obj)},metadata={}))
            else:out.append(n.v4.new_output("display_data",data={"text/plain":str(obj)},metadata={}))
    ns["display"]=capture
    try:
        with contextlib.redirect_stdout(buffer):exec(compile(cell.source,"<notebook-cell>","exec"),ns)
    except Exception:
        traceback.print_exc();raise
    if buffer.getvalue():out.insert(0,n.v4.new_output("stream",name="stdout",text=buffer.getvalue()))
    cell.outputs=out
    print("Executed cell",count,flush=True)
    n.write(nb,path)
nb.metadata.kernelspec={"display_name":"Python 3","language":"python","name":"python3"}
n.write(nb,path)
