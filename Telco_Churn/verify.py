from pathlib import Path
import json,pandas as pd,joblib
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parent
d=pd.read_csv(R/'data/telco_clean.csv');s=json.loads((R/'results/summary.json').read_text())
m=joblib.load(R/'models/best_model.joblib')
schema=json.loads((R/'models/schema.json').read_text())
assert d.shape==(7043,24) and d.ChurnFlag.sum()==1869 and d.isna().sum().sum()==0
p=pd.read_csv(R/'results/test_predictions.csv');test=d.set_index('customerID').loc[p.customerID,schema['features']]
score=m.predict_proba(test)[:,1]
assert abs(roc_auc_score(p.Actual,score)-s['ml']['metrics'][0]['roc_auc'])<1e-10
assert len(p)==1409
print('CSV, model, AUC, predictions: PASS')
from streamlit.testing.v1 import AppTest
at=AppTest.from_file(str(R/'app.py'),default_timeout=30).run()
assert not at.exception, at.exception
assert len(at.metric)==4
print('Streamlit dashboard: PASS',[(x.label,x.value) for x in at.metric])
at.sidebar.radio[0].set_value('Прогноз клиента').run()
assert not at.exception
# Valid coherent row from source, populate form as controls in feature order.
row=d.iloc[0]; ni=si=0
for feature in schema['features']:
    if feature in schema['numeric']:at.number_input(key=feature).set_value(float(row[feature]));ni+=1
    else:at.selectbox(key=feature).set_value(row[feature].item() if hasattr(row[feature],'item') else row[feature]);si+=1
at.button[0].click().run()
assert not at.exception,at.exception
assert not at.error,at.error
assert any(x.label=='Вероятность оттока' for x in at.metric)
print('Streamlit prediction: PASS',[(x.label,x.value) for x in at.metric])
