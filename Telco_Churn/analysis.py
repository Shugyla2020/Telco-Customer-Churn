"""Telco Customer Churn, DTT 3218. Full reproducible analysis."""
from pathlib import Path
import json, hashlib, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, optimize
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.inspection import permutation_importance
import joblib
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; CHART=ROOT/'charts'; RES=ROOT/'results'; MODELS=ROOT/'models'
RAW=DATA/'WA_Fn-UseC_-Telco-Customer-Churn.csv'
for d in (DATA,CHART,RES,MODELS): d.mkdir(exist_ok=True)
sns.set_theme(style='whitegrid',palette=['#087E8B','#E76F51','#344D79','#A4B4C8'])
plt.rcParams.update({'font.family':'DejaVu Sans','axes.titleweight':'bold','figure.dpi':125,'axes.labelcolor':'#18324A','text.color':'#18324A','axes.edgecolor':'#C9D4DE'})
NUM=['tenure','MonthlyCharges','TotalCharges']
BANDS=['0–6','7–12','13–24','25–48','49–72']
def savefig(name):
    plt.tight_layout(); plt.savefig(CHART/f'{name}.png',dpi=165,bbox_inches='tight',facecolor='white'); plt.close()
def clean():
    raw=pd.read_csv(RAW)
    assert raw.shape==(7043,21),raw.shape
    d=raw.copy()
    raw_duplicates=int(d.duplicated().sum())
    duplicate_ids=int(d.customerID.duplicated().sum())
    assert duplicate_ids==0 and raw_duplicates==0
    log=[{'step':'Исходный файл','rows':len(d),'affected':len(d),'detail':'21 столбец, оригинал неизменён'},
         {'step':'Дубликаты','rows':len(d),'affected':duplicate_ids,'detail':'Проверены целые строки и customerID'}]
    original_missing=d.isna().sum().to_dict()
    d['TotalCharges']=pd.to_numeric(d.TotalCharges,errors='coerce')
    blanks=int(d.TotalCharges.isna().sum())
    empty_zero=int((d.TotalCharges.isna() & (d.tenure==0)).sum())
    assert blanks==empty_zero
    d.loc[d.TotalCharges.isna() & d.tenure.eq(0),'TotalCharges']=0
    log.append({'step':'TotalCharges → float, затем 0','rows':len(d),'affected':blanks,'detail':'Пустые строки только при tenure=0; предположение об отсутствии накопленных начислений'})
    assert d.isna().sum().sum()==0
    assert d.tenure.between(0,72).all() and d.MonthlyCharges.ge(0).all() and d.TotalCharges.ge(0).all()
    assert set(d.Churn)=={'Yes','No'}
    log.append({'step':'Диапазоны','rows':len(d),'affected':0,'detail':'tenure 0–72; суммы неотрицательны; IQR-выбросы сохранены как возможные реальные клиенты'})
    d['ChurnFlag']=d.Churn.eq('Yes').astype(int)
    d['TenureBand']=pd.cut(d.tenure,[-1,6,12,24,48,72],labels=BANDS)
    d['ChargeBand']=pd.cut(d.MonthlyCharges,[-np.inf,35,65,90,np.inf],labels=['≤35','35–65','65–90','>90'])
    log.append({'step':'Производные поля','rows':len(d),'affected':len(d),'detail':'ChurnFlag для KPI, TenureBand, ChargeBand для EDA; не используются как ML-признаки'})
    log.append({'step':'ML-кодирование','rows':len(d),'affected':0,'detail':'customerID исключён; StandardScaler, OneHotEncoder(handle_unknown=ignore) и импутация только внутри pipeline/CV'})
    d.to_csv(DATA/'telco_clean.csv',index=False)
    pd.DataFrame(log).to_csv(RES/'cleaning_log.csv',index=False)
    schema=pd.DataFrame({'field':raw.columns,'raw_dtype':raw.dtypes.astype(str).values,'clean_dtype':d[raw.columns].dtypes.astype(str).values,'unique':d[raw.columns].nunique().values,'raw_na':list(original_missing.values()),'after_na':d[raw.columns].isna().sum().values})
    schema.to_csv(RES/'data_dictionary.csv',index=False)
    quality={'rows':len(d),'original_columns':raw.shape[1],'clean_columns':d.shape[1],'sha256':hashlib.sha256(RAW.read_bytes()).hexdigest(),'duplicate_rows':raw_duplicates,'duplicate_ids':duplicate_ids,'blank_total_charges':blanks,'missing_after':int(d.isna().sum().sum())}
    return d,quality
def segment(d,field):
    return d.groupby(field,observed=True).agg(customers=('ChurnFlag','size'),churned=('ChurnFlag','sum'),rate=('ChurnFlag','mean'),monthly=('MonthlyCharges','mean')).reset_index()
def eda(d):
    stats_table=d[NUM].describe().T
    stats_table.to_csv(RES/'descriptive.csv')
    dist=d.groupby('ChurnFlag')[NUM].agg(['mean','median','std'])
    dist.to_csv(RES/'descriptive_by_churn.csv')
    out={}
    for c in NUM:
        q1,q3=d[c].quantile([.25,.75]); iqr=q3-q1; lo,hi=q1-1.5*iqr,q3+1.5*iqr
        out[c]={'q1':float(q1),'q3':float(q3),'lower':float(lo),'upper':float(hi),'count':int(((d[c]<lo)|(d[c]>hi)).sum())}
    pd.DataFrame(out).T.to_csv(RES/'outliers.csv')
    seg={}
    labels={'Contract':'Тип договора','InternetService':'Интернет-услуга','TechSupport':'Техническая поддержка','TenureBand':'Стаж обслуживания, мес.','ChargeBand':'Ежемесячная оплата, ед.','PaymentMethod':'Способ оплаты'}
    for field,lab in labels.items():
        s=segment(d,field); s.to_csv(RES/f'segment_{field}.csv',index=False)
        seg[field]=s.to_dict('records')
    counts=d.Churn.value_counts()
    fig,ax=plt.subplots(figsize=(6.5,3.5)); bars=ax.bar(['Остались','Ушли'],[counts['No'],counts['Yes']],color=['#087E8B','#E76F51']); ax.bar_label(bars,labels=[f"{counts['No']:,} ({counts['No']/len(d):.1%})",f"{counts['Yes']:,} ({counts['Yes']/len(d):.1%})"],padding=5);ax.set_ylim(0,counts.max()*1.17);ax.set_ylabel('Клиенты');ax.set_title('Распределение целевой переменной');savefig('01_churn')
    fig,axs=plt.subplots(1,2,figsize=(9,3.7))
    for ax,c,lab in zip(axs,['MonthlyCharges','tenure'],['Ежемесячная оплата, ед.','Стаж, месяцы']):
        sns.histplot(data=d,x=c,hue='Churn',bins=25,stat='density',common_norm=False,element='step',fill=False,ax=ax,palette={'No':'#087E8B','Yes':'#E76F51'}); ax.set_xlabel(lab);ax.set_ylabel('Плотность')
    fig.suptitle('Распределения по целевой переменной',fontweight='bold');savefig('02_distributions')
    fig,axs=plt.subplots(1,3,figsize=(10,3.6))
    for ax,c in zip(axs,NUM):
        sns.boxplot(data=d,x='Churn',y=c,hue='Churn',legend=False,ax=ax,palette={'No':'#087E8B','Yes':'#E76F51'});ax.set_xlabel('Отток')
    fig.suptitle('Boxplot: медианы, IQR и выбросы',fontweight='bold');savefig('03_boxplots')
    def rate_plot(ax,field):
        s=segment(d,field); vals=s.rate*100
        bars=ax.barh(s[field].astype(str),vals,color=['#E76F51' if v==max(vals) else '#087E8B' for v in vals])
        ax.bar_label(bars,labels=[f'{v:.1f}% (n={n})' for v,n in zip(vals,s.customers)],padding=5,fontsize=9)
        ax.set_xlim(0,max(60,max(vals)+18));ax.set_xlabel('Доля ушедших, %');ax.set_title(labels[field]);ax.invert_yaxis()
    for i,field in enumerate(['Contract','TenureBand','ChargeBand','InternetService','TechSupport','PaymentMethod'],4):
        _,ax=plt.subplots(figsize=(7.4,3.4));rate_plot(ax,field);savefig(f'{i:02d}_{field}')
    return {'n':len(d),'churn':int(d.ChurnFlag.sum()),'rate':float(d.ChurnFlag.mean()),'mean_monthly':float(d.MonthlyCharges.mean()),'monthly_churn_sum':float(d.loc[d.ChurnFlag==1,'MonthlyCharges'].sum()),'segments':seg,'means':{str(k):v for k,v in d.groupby('ChurnFlag')[NUM].mean().to_dict('index').items()},'median':{str(k):v for k,v in d.groupby('ChurnFlag')[NUM].median().to_dict('index').items()},'outliers':out}
def statistics(d):
    cols=NUM+['ChurnFlag','SeniorCitizen']
    corr={}
    for method in ['pearson','spearman']:
        m=d[cols].corr(method=method);m.to_csv(RES/f'{method}_correlation.csv')
        fig,ax=plt.subplots(figsize=(6.7,4.7));sns.heatmap(m,annot=True,fmt='.2f',vmin=-1,vmax=1,cmap='vlag',center=0,square=True,ax=ax);ax.set_title(f'Корреляции {method.capitalize()}');savefig(f'10_{method}')
        corr[method]=m['ChurnFlag'].to_dict()
    tests=[]
    def chi(field,label,sub=d):
        tab=pd.crosstab(sub[field],sub.ChurnFlag); stat,p,dof,exp=stats.chi2_contingency(tab,correction=False);n=tab.to_numpy().sum();v=(stat/(n*min(tab.shape[0]-1,tab.shape[1]-1)))**.5
        tests.append({'hypothesis':label,'test':'χ² независимости','stat':float(stat),'p':float(p),'effect':float(v),'effect_type':'Cramér V','n':int(n),'min_expected':float(exp.min())})
    def mw(field,label):
        a=d.loc[d.ChurnFlag==1,field];b=d.loc[d.ChurnFlag==0,field];u,p=stats.mannwhitneyu(a,b,alternative='two-sided');effect=2*u/(len(a)*len(b))-1
        tests.append({'hypothesis':label,'test':'Mann–Whitney U','stat':float(u),'p':float(p),'effect':float(effect),'effect_type':'rank-biserial','n':len(d)})
    chi('Contract','H1: договор связан с оттоком')
    mw('MonthlyCharges','H2: оплата различается')
    mw('tenure','H3: стаж различается')
    chi('InternetService','H4: интернет связан с оттоком')
    chi('TechSupport','H5: поддержка связана с оттоком (только интернет)',d[d.InternetService!='No'])
    chi('PaymentMethod','H6: способ оплаты связан с оттоком')
    # Holm step-down adjustment (family of six exploratory tests)
    ps=np.array([t['p'] for t in tests]); order=ps.argsort(); adjusted=np.maximum.accumulate((len(ps)-np.arange(len(ps)))*ps[order]).clip(0,1)
    for j,i in enumerate(order):tests[i]['p_holm']=float(adjusted[j]);tests[i]['reject_0.05']=bool(adjusted[j]<.05)
    pd.DataFrame(tests).to_csv(RES/'hypothesis_tests.csv',index=False)
    # Unpenalized logistic regression for inference; intentionally parsimonious, specific reference levels.
    a=pd.DataFrame({'Intercept':1.,'tenure_12_months':d.tenure/12,'monthly_10_units':d.MonthlyCharges/10,'contract_one_year':d.Contract.eq('One year').astype(float),'contract_two_year':d.Contract.eq('Two year').astype(float),'fiber':d.InternetService.eq('Fiber optic').astype(float),'no_internet':d.InternetService.eq('No').astype(float),'tech_support_yes':d.TechSupport.eq('Yes').astype(float),'electronic_check':d.PaymentMethod.eq('Electronic check').astype(float)})
    A=a.to_numpy(); y=d.ChurnFlag.to_numpy()
    def obj(b):z=A@b;return np.logaddexp(0,z).sum()-y@z
    def grad(b):return A.T@(expit(A@b)-y)
    def hess(b):p=expit(A@b);return (A.T*(p*(1-p)))@A
    fit=optimize.minimize(obj,np.zeros(A.shape[1]),jac=grad,hess=hess,method='trust-exact')
    assert np.linalg.norm(grad(fit.x))<.01
    se=np.sqrt(np.diag(np.linalg.inv(hess(fit.x))));z=fit.x/se
    lr=pd.DataFrame({'term':a.columns,'coef':fit.x,'se':se,'OR':np.exp(fit.x),'CI_low':np.exp(fit.x-1.96*se),'CI_high':np.exp(fit.x+1.96*se),'p':2*stats.norm.sf(abs(z))})
    lr.to_csv(RES/'logistic_inference.csv',index=False)
    plot=lr.iloc[1:].copy();fig,ax=plt.subplots(figsize=(8,4.5));ax.errorbar(plot.OR,range(len(plot)),xerr=[plot.OR-plot.CI_low,plot.CI_high-plot.OR],fmt='o',color='#087E8B',capsize=3);ax.set_yticks(range(len(plot)),plot.term);ax.axvline(1,color='#E76F51',ls='--');ax.set_xscale('log');ax.set_xlabel('Отношение шансов (95% ДИ), лог. шкала');ax.set_title('Логистическая регрессия: условные ассоциации');ax.invert_yaxis();savefig('11_odds_ratios')
    return {'correlation':corr,'tests':tests,'logistic':lr.to_dict('records')}
def machine_learning(d):
    features=[c for c in d.columns if c not in ['customerID','Churn','ChurnFlag','TenureBand','ChargeBand']]
    X=d[features];y=d.ChurnFlag
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    pd.DataFrame({'customerID':d.customerID,'split':np.where(d.index.isin(Xte.index),'test','train')}).to_csv(RES/'split.csv',index=False)
    nums=NUM;cats=[c for c in features if c not in nums]
    pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cats)])
    models={
      'Logistic Regression':(LogisticRegression(max_iter=1500,random_state=42),{'model__C':[.05,.2,1,5],'model__class_weight':[None,'balanced']}),
      'K-Nearest Neighbors':(KNeighborsClassifier(),{'model__n_neighbors':[11,25,45,75],'model__weights':['uniform','distance']}),
      'Decision Tree':(DecisionTreeClassifier(random_state=42),{'model__max_depth':[3,5,8],'model__min_samples_leaf':[20,50],'model__class_weight':[None,'balanced']}),
      'Random Forest':(RandomForestClassifier(n_estimators=120,random_state=42,n_jobs=1),{'model__max_depth':[5,10,None],'model__min_samples_leaf':[5,20],'model__class_weight':[None,'balanced']}),
      'Gradient Boosting':(GradientBoostingClassifier(random_state=42),{'model__n_estimators':[75,150],'model__learning_rate':[.04,.1],'model__max_depth':[2,3]})}
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    fitted={}; rows=[]; predictions=pd.DataFrame({'customerID':d.loc[Xte.index,'customerID'].values,'Actual':yte.values})
    fig_roc,ax_roc=plt.subplots(figsize=(7,5));fig_pr,ax_pr=plt.subplots(figsize=(7,5))
    fig_cm,axs=plt.subplots(2,3,figsize=(10,6));axs=axs.ravel()
    for i,(name,(est,params)) in enumerate(models.items()):
        pipe=Pipeline([('pre',pre),('model',est)])
        grid=GridSearchCV(pipe,params,scoring='roc_auc',cv=cv,n_jobs=2,refit=True,return_train_score=False)
        grid.fit(Xtr,ytr)
        best=grid.best_estimator_; fitted[name]=best
        p=best.predict_proba(Xte)[:,1]; pred=(p>=.5).astype(int)
        cm=confusion_matrix(yte,pred);tn,fp,fn,tp=cm.ravel()
        row={'model':name,'cv_roc_auc':float(grid.best_score_),'cv_sd':float(grid.cv_results_['std_test_score'][grid.best_index_]),'accuracy':accuracy_score(yte,pred),'precision':precision_score(yte,pred,zero_division=0),'recall':recall_score(yte,pred),'f1':f1_score(yte,pred),'roc_auc':roc_auc_score(yte,p),'average_precision':average_precision_score(yte,p),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'params':grid.best_params_}
        rows.append(row);print(name,round(row['cv_roc_auc'],4),round(row['roc_auc'],4),flush=True)
        predictions[name]=p
        pd.DataFrame(grid.cv_results_).to_csv(RES/f"cv_{i+1}.csv",index=False)
        fpr,tpr,_=roc_curve(yte,p);ax_roc.plot(fpr,tpr,label=f"{name} ({row['roc_auc']:.3f})",lw=1.7)
        precision,recall,_=precision_recall_curve(yte,p);ax_pr.plot(recall,precision,label=f"{name} ({row['average_precision']:.3f})",lw=1.7)
        sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',cbar=False,ax=axs[i],xticklabels=['No','Yes'],yticklabels=['No','Yes']);axs[i].set_title(name,fontsize=10);axs[i].set_xlabel('Прогноз');axs[i].set_ylabel('Факт')
    axs[-1].axis('off')
    for fig,ax,name in [(fig_roc,ax_roc,'13_roc'),(fig_pr,ax_pr,'14_precision_recall')]:
        if name=='13_roc':ax.plot([0,1],[0,1],ls='--',color='gray');ax.set(xlabel='False Positive Rate',ylabel='True Positive Rate',title='ROC-кривые на тестовой выборке')
        else:ax.axhline(yte.mean(),ls='--',color='gray');ax.set(xlabel='Recall',ylabel='Precision',title='Precision–Recall (AP в легенде)')
        ax.legend(fontsize=8,loc='best');plt.figure(fig.number);savefig(name)
    plt.figure(fig_cm.number);savefig('12_confusion_matrices')
    m=pd.DataFrame(rows).sort_values('cv_roc_auc',ascending=False);m.to_csv(RES/'model_metrics.csv',index=False);predictions.to_csv(RES/'test_predictions.csv',index=False)
    chosen=m.iloc[0]['model'];best=fitted[chosen];joblib.dump(best,MODELS/'best_model.joblib',compress=3)
    pi=permutation_importance(best,Xte,yte,scoring='roc_auc',n_repeats=8,random_state=42,n_jobs=2)
    imp=pd.DataFrame({'feature':features,'importance':pi.importances_mean,'sd':pi.importances_std}).sort_values('importance',ascending=False);imp.to_csv(RES/'permutation_importance.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4.6));top=imp.head(10).iloc[::-1];ax.barh(top.feature,top.importance,xerr=top.sd,color='#087E8B',alpha=.85);ax.axvline(0,color='#C1CFD9');ax.set(xlabel='Снижение ROC-AUC при перемешивании',title=f'Permutation importance: {chosen}');savefig('16_importance')
    fig,ax=plt.subplots(figsize=(9,4.6));m.set_index('model')[['accuracy','precision','recall','f1','roc_auc']].plot.bar(ax=ax,width=.82,color=['#8499AD','#087E8B','#E76F51','#51688D','#16364B']);ax.set_ylim(0,1);ax.set_ylabel('Метрика');ax.set_xlabel('');ax.tick_params(axis='x',rotation=17);ax.legend(ncol=3,fontsize=9);ax.set_title('Сравнение пяти моделей на тесте');savefig('15_model_comparison')
    schema={'features':features,'numeric':nums,'categorical':cats,'options':{c:sorted(X[c].unique().tolist()) for c in cats},'defaults':{c:(float(X[c].median()) if c in nums else X[c].mode().iloc[0].item() if hasattr(X[c].mode().iloc[0],'item') else X[c].mode().iloc[0]) for c in features},'model':chosen,'threshold':.5}
    (MODELS/'schema.json').write_text(json.dumps(schema,ensure_ascii=False,indent=2),encoding='utf-8')
    return {'train_n':len(Xtr),'test_n':len(Xte),'train_churn':int(ytr.sum()),'test_churn':int(yte.sum()),'baseline_accuracy':float(1-yte.mean()),'chosen':chosen,'metrics':m.to_dict('records'),'importance':imp.to_dict('records'),'features':features}
def run():
    d,q=clean();e=eda(d);s=statistics(d);m=machine_learning(d)
    result={'quality':q,'eda':e,'stats':s,'ml':m}
    (RES/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    return result
if __name__=='__main__':run()
