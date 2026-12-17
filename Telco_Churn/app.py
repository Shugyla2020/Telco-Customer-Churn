"""Streamlit dashboard and churn-score demonstration."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Telco Churn Analytics',page_icon='📊',layout='wide')
st.markdown("""<style>
.stApp {background:#f3f6f9} [data-testid=stSidebar]{background:#e4edf5}
[data-testid=stMetric]{background:white;border:1px solid #d5e0ea;border-radius:12px;padding:16px}
h1,h2,h3{color:#16364b} div[data-testid=stMainBlockContainer]{padding-top:2rem}
</style>""",unsafe_allow_html=True)
@st.cache_data
def get_data():return pd.read_csv(ROOT/'data/telco_clean.csv')
@st.cache_resource
def get_model():return joblib.load(ROOT/'models/best_model.joblib')
d=get_data(); schema=json.loads((ROOT/'models/schema.json').read_text())
st.title('Telco Customer Churn')
st.caption('META University · DTT 3218 · Аналитика клиентского оттока и прогнозирование')
page=st.sidebar.radio('Раздел',['Аналитический дашборд','Прогноз клиента','Качество моделей'])
names={'Month-to-month':'Помесячный','One year':'1 год','Two year':'2 года','Fiber optic':'Оптоволокно','DSL':'DSL','No':'Нет','Yes':'Да','No internet service':'Нет интернета'}
def fmt(x):return str(names.get(x,x))
if page=='Аналитический дашборд':
    st.sidebar.subheader('Фильтры')
    filtered=d.copy()
    for col,label in [('Contract','Тип договора'),('InternetService','Интернет'),('TechSupport','Поддержка'),('TenureBand','Стаж')]:
        vals=sorted(d[col].unique()); choices=st.sidebar.multiselect(label,vals,default=vals,format_func=fmt,key=col);filtered=filtered[filtered[col].isin(choices)]
    minc,maxc=float(d.MonthlyCharges.min()),float(d.MonthlyCharges.max())
    range_c=st.sidebar.slider('Оплата, ед.',minc,maxc,(minc,maxc));filtered=filtered[filtered.MonthlyCharges.between(*range_c)]
    a,b,c,e=st.columns(4)
    a.metric('Клиенты',f'{len(filtered):,}');b.metric('Ушли',f'{filtered.ChurnFlag.sum():,}');c.metric('Churn Rate',f'{filtered.ChurnFlag.mean():.1%}' if len(filtered) else '—');e.metric('Средняя оплата',f'{filtered.MonthlyCharges.mean():.2f}' if len(filtered) else '—')
    if filtered.empty:st.warning('Нет клиентов по выбранным условиям. Измените фильтры.');st.stop()
    def chart(field,title):
        t=filtered.groupby(field).ChurnFlag.agg(['size','sum','mean']).reset_index();t['rate']=t['mean']*100;t['segment']=t[field].map(fmt)
        fig=px.bar(t,x='segment',y='rate',text='rate',custom_data=['size','sum'],color='rate',color_continuous_scale=['#9dcbd1','#087e8b','#e76f51'],title=title)
        fig.update_traces(texttemplate='%{text:.1f}%',hovertemplate='%{x}<br>Отток: %{y:.1f}%<br>Всего: %{customdata[0]}<br>Ушли: %{customdata[1]}<extra></extra>')
        fig.update_layout(coloraxis_showscale=False,yaxis_title='Отток, %',xaxis_title=None,template='plotly_white',height=350)
        return fig
    x,y=st.columns(2)
    x.plotly_chart(chart('Contract','Отток по типу договора'),use_container_width=True)
    y.plotly_chart(chart('TenureBand','Отток по стажу'),use_container_width=True)
    x,y=st.columns(2)
    x.plotly_chart(chart('InternetService','Интернет-услуги'),use_container_width=True)
    y.plotly_chart(chart('TechSupport','Техническая поддержка'),use_container_width=True)
    st.subheader('Сегментация')
    st.dataframe(filtered.groupby(['Contract','TenureBand']).agg(Клиенты=('ChurnFlag','size'),Ушли=('ChurnFlag','sum'),Отток=('ChurnFlag','mean'),Средняя_оплата=('MonthlyCharges','mean')).reset_index(),use_container_width=True,column_config={'Отток':st.column_config.NumberColumn(format='percent')})
    st.download_button('Скачать отфильтрованные данные',filtered.to_csv(index=False).encode('utf-8-sig'),'telco_filtered.csv','text/csv')
elif page=='Прогноз клиента':
    st.subheader('Оценка вероятности оттока')
    st.caption(f"Модель: {schema['model']}. Порог 0.50. Вероятность не является гарантией и требует калибровки на данных оператора.")
    values={}
    with st.form('score'):
        cols=st.columns(3)
        for i,feature in enumerate(schema['features']):
            with cols[i%3]:
                default=schema['defaults'][feature]
                if feature in schema['numeric']:
                    max_val=72. if feature=='tenure' else 200. if feature=='MonthlyCharges' else 15000.
                    values[feature]=st.number_input(feature,min_value=0.,max_value=max_val,value=float(default),step=1. if feature=='tenure' else .05,key=feature)
                else:
                    opts=schema['options'][feature];values[feature]=st.selectbox(feature,opts,index=opts.index(default),format_func=fmt,key=feature)
        submit=st.form_submit_button('Рассчитать риск',type='primary')
    if submit:
        inconsistent=[]
        internet=values['InternetService'];phone=values['PhoneService']
        for k in ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']:
            if (internet=='No')!=(values[k]=='No internet service'):inconsistent.append(k)
        if (phone=='No')!=(values['MultipleLines']=='No phone service'):inconsistent.append('MultipleLines')
        if values['tenure']==0 and values['TotalCharges']!=0:inconsistent.append('TotalCharges при нулевом стаже')
        if inconsistent:st.error('Исправьте несовместимые услуги/поля: '+', '.join(inconsistent))
        else:
            p=float(get_model().predict_proba(pd.DataFrame([values],columns=schema['features']))[0,1])
            a,b=st.columns([1,2]);a.metric('Вероятность оттока',f'{p:.1%}');a.write('Повышенный риск' if p>=.5 else 'Ниже порога 50%')
            fig=go.Figure(go.Indicator(mode='gauge+number',value=p*100,number={'suffix':'%'},gauge={'axis':{'range':[0,100]},'bar':{'color':'#087e8b'},'steps':[{'range':[0,50],'color':'#d7e9e8'},{'range':[50,100],'color':'#f5dfd6'}],'threshold':{'line':{'color':'#E76F51','width':4},'value':50}},title={'text':'Оценка риска'}));fig.update_layout(height=300);b.plotly_chart(fig,use_container_width=True)
            st.info('Рекомендация: проверить качество обслуживания и предложить подходящий вариант договора.' if p>=.5 else 'Рекомендация: стандартный мониторинг удовлетворённости.')
else:
    st.subheader('Сравнение моделей')
    m=pd.read_csv(ROOT/'results/model_metrics.csv');st.dataframe(m[['model','cv_roc_auc','accuracy','precision','recall','f1','roc_auc','average_precision']].round(4),use_container_width=True)
    st.caption('Победитель определён по среднему ROC-AUC на 5-fold CV обучающей части, а не по тесту.')
    for img in ['13_roc','14_precision_recall','12_confusion_matrices','16_importance']:st.image(str(ROOT/'charts'/f'{img}.png'))
st.caption('Источник: Kaggle / blastchar / Telco Customer Churn, учебная выборка IBM. Не данные казахстанского оператора.')
