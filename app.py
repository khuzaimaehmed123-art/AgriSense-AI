"""AgriSense AI - Flask data science project. All ML models are classical tabular models (no CNN)."""
from pathlib import Path
import io, json, sqlite3, math, traceback
from datetime import datetime
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.cluster import KMeans

BASE=Path(__file__).resolve().parent
DATA=BASE/'data'; MODELS=BASE/'models'; DATA.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
CSV=DATA/'agrisense_synthetic.csv'; DB=DATA/'history.sqlite3'; SCALE_FILE=DATA/'feature_scaling.json'
app=Flask(__name__); app.config['MAX_CONTENT_LENGTH']=12*1024*1024
FEATURES=['N','P','K','temperature','humidity','ph','rainfall']
TARGET='label'; YIELD='yield_t_ha'
df=pd.DataFrame(); crop_model=None; yield_model=None; crop_classes=[]; model_metrics={}; yield_metrics={}; model_note='Synthetic demonstration data'; feature_scaling=None

def generate_dataset(n=900, seed=42):
    """Create a labelled synthetic dataset for repeatable classroom demonstrations."""
    rng=np.random.default_rng(seed)
    crops=np.array(['rice','maize','chickpea','kidneybeans','cotton','jute','coffee','wheat','mungbean','banana','mango','grapes'])
    centers={'rice':[85,45,40,26,82,6.2,210],'maize':[75,48,42,24,65,6.5,85],'chickpea':[40,65,78,20,18,7.1,65], 'kidneybeans':[20,68,20,20,22,5.8,105], 'cotton':[115,46,20,27,55,6.8,75], 'jute':[80,45,40,25,80,6.4,175], 'coffee':[100,25,30,23,60,6.0,150], 'wheat':[65,42,35,18,45,6.8,65], 'mungbean':[25,60,20,28,55,6.7,55], 'banana':[100,80,50,27,78,6.2,105], 'mango':[20,25,30,30,50,5.8,95], 'grapes':[25,125,200,24,55,6.4,70]}
    rows=[]
    for i in range(n):
        crop=str(rng.choice(crops)); c=np.array(centers[crop],float); vals=c+rng.normal(0,[12,12,12,3,10,.45,30])
        vals=np.maximum(vals,[0,0,0,5,5,3,0]); N,P,K,t,h,ph,rain=vals
        y=max(.4, {'rice':4.2,'maize':5.1,'chickpea':1.4,'kidneybeans':1.8,'cotton':2.6,'jute':2.8,'coffee':1.2,'wheat':3.4,'mungbean':1.1,'banana':28,'mango':8,'grapes':12}[crop]+.012*N+.008*rain+rng.normal(0,.65))
        rows.append([round(N,2),round(P,2),round(K,2),round(t,2),round(h,2),round(ph,2),round(rain,2),crop,round(y,2),str(rng.choice(['Punjab','Sindh','KPK','Balochistan'])),int(rng.integers(1,5)),str(rng.choice(['Rabi','Kharif']))])
    out=pd.DataFrame(rows,columns=FEATURES+[TARGET,YIELD,'district','area_ha','season'])
    # Deliberately add data-quality issues for cleaning demonstrations.
    for col in ['N','P','humidity','ph']:
        out.loc[rng.choice(out.index,size=18,replace=False),col]=np.nan
    out=pd.concat([out,out.sample(12,random_state=seed)],ignore_index=True)
    out.loc[0,'rainfall']=950; out.loc[1,'N']=450
    return out

def db_init():
    with sqlite3.connect(DB) as con:
        con.execute('CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, task TEXT, input_json TEXT, result_json TEXT)')

def save_history(task, inp, result):
    with sqlite3.connect(DB) as con:
        con.execute('INSERT INTO history(created_at,task,input_json,result_json) VALUES(?,?,?,?)',(datetime.now().isoformat(timespec='seconds'),task,json.dumps(inp),json.dumps(result)))

def train_models(frame, uploaded=False):
    global crop_model,yield_model,crop_classes,model_metrics,yield_metrics,model_note
    crop_model=None; yield_model=None; crop_classes=[]; model_metrics={}; yield_metrics={}
    valid=frame.dropna(subset=FEATURES+[TARGET]).copy()
    if len(valid)>=30 and valid[TARGET].nunique()>=2:
        X=valid[FEATURES]; y=valid[TARGET].astype(str)
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.22,random_state=42,stratify=y if y.value_counts().min()>=2 else None)
        prep=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])
        candidates={'Logistic Regression':LogisticRegression(max_iter=1500),'KNN':KNeighborsClassifier(n_neighbors=min(5,max(1,len(Xtr)-1))),'Decision Tree':DecisionTreeClassifier(max_depth=12,random_state=42),'Random Forest':RandomForestClassifier(n_estimators=160,random_state=42)}
        model_metrics={}; best=None; bestscore=-1
        for name,est in candidates.items():
            pipe=Pipeline([('prep',prep),('model',est)])
            try:
                pipe.fit(Xtr,ytr); pred=pipe.predict(Xte); score=accuracy_score(yte,pred)
                model_metrics[name]={'accuracy':round(score,4),'precision':round(precision_score(yte,pred,average='weighted',zero_division=0),4),'recall':round(recall_score(yte,pred,average='weighted',zero_division=0),4),'f1':round(f1_score(yte,pred,average='weighted',zero_division=0),4),'matrix':confusion_matrix(yte,pred,labels=sorted(y.unique())).tolist(),'labels':sorted(y.unique())}
                if score>bestscore: bestscore=score; best=pipe
            except Exception: continue
        if best is not None: crop_model=best; crop_classes=sorted(y.unique())
    else:
        model_metrics={}
    # Yield training is enabled only when a usable numeric yield target exists.
    vy=frame.dropna(subset=FEATURES+[YIELD]).copy()
    if len(vy)>=30:
        X=vy[FEATURES]; y=pd.to_numeric(vy[YIELD],errors='coerce'); mask=y.notna(); X=X.loc[mask]; y=y.loc[mask]
        if len(y)>=30:
            Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.22,random_state=42)
            reg_candidates={'Linear Regression':LinearRegression(),'Random Forest Regressor':RandomForestRegressor(n_estimators=160,random_state=42)}
            reg_results={}; best_reg=None; best_rmse=float('inf')
            for reg_name,reg_est in reg_candidates.items():
                reg_pipe=Pipeline([('prep',SimpleImputer(strategy='median')),('model',reg_est)])
                reg_pipe.fit(Xtr,ytr); reg_pred=reg_pipe.predict(Xte); reg_rmse=math.sqrt(mean_squared_error(yte,reg_pred))
                reg_results[reg_name]={'mae':round(mean_absolute_error(yte,reg_pred),3),'rmse':round(reg_rmse,3),'r2':round(r2_score(yte,reg_pred),3),'actual':np.round(yte.iloc[:60].values,2).tolist(),'predicted':np.round(reg_pred[:60],2).tolist()}
                if reg_rmse<best_rmse: best_rmse=reg_rmse; best_reg=reg_pipe; best_reg_result=reg_results[reg_name]
            yield_model=best_reg; yield_metrics={**best_reg_result,'selected':min(reg_results,key=lambda k:reg_results[k]['rmse']),'models':reg_results}
    model_note='Models retrained from uploaded CSV' if uploaded else 'Synthetic demonstration data'

def prediction_frame(values):
    frame=pd.DataFrame([values])
    if feature_scaling:
        for col,params in feature_scaling.items(): frame[col]=(frame[col]-params['mean'])/params['std']
    return frame

def initialize():
    global df
    db_init()
    global feature_scaling
    if SCALE_FILE.exists():
        try: feature_scaling=json.loads(SCALE_FILE.read_text(encoding='utf-8'))
        except Exception: feature_scaling=None
    if CSV.exists(): df=pd.read_csv(CSV)
    else: df=generate_dataset(); df.to_csv(CSV,index=False)
    train_models(df)

@app.route('/')
def home(): return render_template('index.html')
@app.get('/api/overview')
def overview():
    return jsonify({'rows':len(df),'columns':len(df.columns),'missing':int(df.isna().sum().sum()),'duplicates':int(df.duplicated().sum()),'synthetic':model_note.startswith('Synthetic'),'note':model_note,'crop_count':int(df[TARGET].nunique()) if TARGET in df else 0,'columns_list':list(df.columns)})
@app.get('/api/data')
def data_info():
    sample=df.head(100).replace({np.nan:None}).to_dict(orient='records')
    return jsonify({'columns':list(df.columns),'types':{c:str(t) for c,t in df.dtypes.items()},'missing':df.isna().sum().to_dict(),'duplicates':int(df.duplicated().sum()),'rows':len(df),'preview':sample})
@app.get('/api/download')
def download(): return send_file(CSV,as_attachment=True,download_name='agrisense_dataset.csv')
@app.post('/api/upload')
def upload():
    global df,feature_scaling
    f=request.files.get('file')
    if not f or not f.filename.lower().endswith('.csv'): return jsonify(error='Please choose a CSV file.'),400
    try: incoming=pd.read_csv(f)
    except Exception as e: return jsonify(error=f'Could not read CSV: {e}'),400
    missing=[c for c in FEATURES if c not in incoming.columns]
    if missing: return jsonify(error='CSV is missing required soil/weather columns: '+', '.join(missing)+'. Required: '+', '.join(FEATURES)),400
    for c in FEATURES: incoming[c]=pd.to_numeric(incoming[c],errors='coerce')
    if TARGET not in incoming: return jsonify(error=f'CSV must also contain a "{TARGET}" column to train crop recommendation. Your dataset was not loaded.'),400
    if incoming[TARGET].nunique()<2: return jsonify(error='The label column needs at least two crop classes.'),400
    df=incoming; feature_scaling=None
    if SCALE_FILE.exists(): SCALE_FILE.unlink()
    df.to_csv(CSV,index=False); train_models(df,uploaded=True)
    return jsonify(message='CSV loaded and supported models retrained.',rows=len(df),yield_trained=yield_model is not None,model_note=model_note)
@app.post('/api/clean')
def clean():
    global df,feature_scaling
    body=request.get_json(force=True); action=body.get('action'); before=len(df); missing_before=int(df.isna().sum().sum()); dup_before=int(df.duplicated().sum())
    work=df.copy()
    if action=='missing':
        for c in work.select_dtypes(include=np.number): work[c]=work[c].fillna(work[c].median())
        for c in work.select_dtypes(exclude=np.number):
            if work[c].isna().any(): work[c]=work[c].fillna(work[c].mode().iloc[0] if not work[c].mode().empty else 'Unknown')
    elif action=='duplicates': work=work.drop_duplicates()
    elif action=='outliers':
        for c in work.select_dtypes(include=np.number):
            q1,q3=work[c].quantile([.25,.75]); iqr=q3-q1
            if iqr>0: work=work[work[c].between(q1-3*iqr,q3+3*iqr)]
    elif action=='scale':
        # Store training-set scaling parameters so prediction inputs receive the same transformation.
        if feature_scaling is None:
            feature_scaling={}
            for c in FEATURES:
                mean=work[c].mean(); sd=work[c].std()
                if pd.notna(sd) and sd>0:
                    feature_scaling[c]={'mean':float(mean),'std':float(sd)}
                    work[c]=(work[c]-mean)/sd
            SCALE_FILE.write_text(json.dumps(feature_scaling),encoding='utf-8')
    elif action=='encode':
        for c in work.select_dtypes(exclude=np.number): work[c]=work[c].astype('category').cat.codes
    else: return jsonify(error='Unknown cleaning operation.'),400
    df=work.reset_index(drop=True); df.to_csv(CSV,index=False); train_models(df)
    return jsonify(before_rows=before,after_rows=len(df),missing_before=missing_before,missing_after=int(df.isna().sum().sum()),duplicates_before=dup_before,duplicates_after=int(df.duplicated().sum()),removed=before-len(df),message=f'{action.title()} operation applied to the active dataset.')
@app.get('/api/eda')
def eda():
    nums=df.select_dtypes(include=np.number); col=request.args.get('column')
    if col not in nums: col=nums.columns[0] if len(nums.columns) else None
    stats={}
    if col:
        s=nums[col].dropna(); stats={'column':col,'count':int(s.count()),'mean':float(s.mean()),'median':float(s.median()),'mode':float(s.mode().iloc[0]) if not s.mode().empty else None,'variance':float(s.var()),'std':float(s.std()),'q1':float(s.quantile(.25)),'q3':float(s.quantile(.75)),'min':float(s.min()),'max':float(s.max()),'hist':[a.tolist() for a in np.histogram(s,bins=12)]}
    corr=nums.corr(numeric_only=True).round(3).fillna(0)
    categories=df[TARGET].value_counts().head(12) if TARGET in df else pd.Series(dtype=int)
    return jsonify(stats=stats,numeric=list(nums.columns),correlation={'labels':list(corr.columns),'values':corr.values.tolist()},crop_bar={'labels':categories.index.tolist(),'values':categories.values.tolist()},scatter={'x':df['rainfall'].fillna(0).head(160).tolist() if 'rainfall' in df else [],'y':df[YIELD].fillna(0).head(160).tolist() if YIELD in df else []},rows=len(df))
@app.post('/api/probability')
def probability():
    b=request.get_json(force=True); event=str(b.get('event','')).strip(); given=str(b.get('given','')).strip()
    if TARGET not in df or not event: return jsonify(error='Enter a crop label to calculate its probability.'),400
    p=float((df[TARGET].astype(str)==event).mean()); result={'p_event':round(p,4),'p_given':None,'conditional':None,'bayes':None,'count':int((df[TARGET].astype(str)==event).sum()),'total':len(df)}
    if given and given in df:
        sub=df[df[given].astype(str)==str(b.get('value',''))]
        result['conditional']=round(float((sub[TARGET].astype(str)==event).mean()),4) if len(sub) else None
    return jsonify(result)
@app.post('/api/crop')
def crop_predict():
    global crop_model
    b=request.get_json(force=True)
    try: vals={k:float(b[k]) for k in FEATURES}
    except Exception: return jsonify(error='Enter a valid number for every soil and weather field.'),400
    limits={'N':(0,300),'P':(0,300),'K':(0,300),'temperature':(-5,60),'humidity':(0,100),'ph':(0,14),'rainfall':(0,1000)}
    for k,(lo,hi) in limits.items():
        if not lo<=vals[k]<=hi: return jsonify(error=f'{k} must be between {lo} and {hi}.'),400
    if crop_model is None: return jsonify(error='A crop model is not available. Upload a labelled CSV with the required columns.'),400
    X=prediction_frame(vals); probs=crop_model.predict_proba(X)[0]; classes=crop_model.classes_; order=np.argsort(probs)[::-1][:3]
    result=[{'crop':str(classes[i]),'confidence':round(float(probs[i])*100,1)} for i in order]
    save_history('Crop recommendation',vals,result); return jsonify(recommendations=result,note='Scores are model probabilities, not guaranteed field outcomes.')
@app.post('/api/yield')
def predict_yield():
    b=request.get_json(force=True)
    try: vals={k:float(b[k]) for k in FEATURES}
    except Exception: return jsonify(error='Enter valid numbers for all seven soil/weather fields.'),400
    limits={'N':(0,300),'P':(0,300),'K':(0,300),'temperature':(-5,60),'humidity':(0,100),'ph':(0,14),'rainfall':(0,1000)}
    for k,(lo,hi) in limits.items():
        if not lo<=vals[k]<=hi: return jsonify(error=f'{k} must be between {lo} and {hi}.'),400
    if yield_model is None: return jsonify(error='Yield model unavailable: dataset needs at least 30 complete rows with numeric yield_t_ha.'),400
    pred=float(yield_model.predict(prediction_frame(vals))[0]); result={'yield_t_ha':round(pred,2),'metrics':yield_metrics,'note':'Estimate based on the active dataset; not a guaranteed yield.'}; save_history('Yield prediction',vals,result); return jsonify(result)
@app.post('/api/fertilizer')
def fertilizer():
    b=request.get_json(force=True); crop=str(b.get('crop','')).strip()
    try: n,p,k=[float(b[x]) for x in ['N','P','K']]
    except Exception: return jsonify(error='Enter valid N, P and K values.'),400
    if not crop or any(x<0 or x>300 for x in [n,p,k]): return jsonify(error='Select a crop and enter nutrient values from 0 to 300.'),400
    low=[name for name,v in [('Nitrogen',n),('Phosphorus',p),('Potassium',k)] if v<35]
    msg='Your entered N-P-K values are not obviously low under this demo threshold.' if not low else 'Potentially low nutrient indicator(s): '+', '.join(low)+'.'
    advice={'Nitrogen':'Review a locally approved nitrogen source and split-application schedule.','Phosphorus':'Check soil-test phosphorus and locally approved placement guidance.','Potassium':'Check soil-test potassium and crop-specific local recommendations.'}
    out={'crop':crop,'indicators':low,'summary':msg,'guidance':[advice[x] for x in low] if low else ['Use a soil test and the local agriculture department recommendation before applying fertilizer.'],'disclaimer':'Educational screening only; thresholds are simplified and are not a fertilizer dose prescription.'}; save_history('Fertilizer advisory',b,out); return jsonify(out)
@app.get('/api/cluster')
def cluster():
    cols=['N','P','K','temperature','humidity','ph','rainfall']; x=df[cols].apply(pd.to_numeric,errors='coerce').fillna(df[cols].median()).fillna(0)
    if len(x)<4: return jsonify(error='At least four records are needed for clustering.'),400
    ks=list(range(2,min(8,len(x)-1)+1)); inertia=[]
    for k in ks: inertia.append(round(float(KMeans(n_clusters=k,random_state=42,n_init=10).fit(x).inertia_),2))
    km=KMeans(n_clusters=min(4,len(x)),random_state=42,n_init=10); labels=km.fit_predict(x)
    return jsonify(k=4,counts=pd.Series(labels).value_counts().sort_index().tolist(),elbow={'k':ks,'inertia':inertia},message='Groups are statistical similarities, not official farm categories.')
@app.get('/api/compare')
def compare(): return jsonify(models=model_metrics,yield_metrics=yield_metrics,labels=crop_classes,note=model_note)
@app.get('/api/history')
def history():
    with sqlite3.connect(DB) as con: rows=con.execute('SELECT id,created_at,task,input_json,result_json FROM history ORDER BY id DESC LIMIT 100').fetchall()
    return jsonify(items=[{'id':r[0],'created_at':r[1],'task':r[2],'input':json.loads(r[3]),'result':json.loads(r[4])} for r in rows])
@app.get('/api/report')
def report():
    with sqlite3.connect(DB) as con: rows=con.execute('SELECT created_at,task,input_json,result_json FROM history ORDER BY id DESC').fetchall()
    lines=['AgriSense AI - Project Activity Report',f'Generated: {datetime.now().isoformat(timespec="seconds")}',f'Dataset rows: {len(df)}',f'Dataset columns: {len(df.columns)}',f'Dataset note: {model_note}','', 'PREDICTION HISTORY']
    for r in rows: lines += [f'{r[0]} | {r[1]}',f'Input: {r[2]}',f'Result: {r[3]}','']
    buf=io.BytesIO(('\n'.join(lines)).encode('utf-8')); buf.seek(0); return send_file(buf,as_attachment=True,download_name='agrisense_report.txt',mimetype='text/plain')
@app.get('/api/weather')
def weather():
    # Open-Meteo geocoding + forecast; requests is part of Flask's dependency stack but explicitly listed in requirements.
    import requests
    city=request.args.get('city','Lahore').strip()
    if not city or len(city)>80: return jsonify(error='Enter a city name (up to 80 characters).'),400
    try:
        geo=requests.get('https://geocoding-api.open-meteo.com/v1/search',params={'name':city,'count':1,'language':'en','format':'json'},timeout=12).json()
        if not geo.get('results'): return jsonify(error='City not found. Try another spelling.'),404
        place=geo['results'][0]; lat,lon=place['latitude'],place['longitude']
        wx=requests.get('https://api.open-meteo.com/v1/forecast',params={'latitude':lat,'longitude':lon,'daily':'temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max','current':'temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m','timezone':'auto','forecast_days':7},timeout=12).json()
        return jsonify(place={'name':place['name'],'country':place.get('country','')},current=wx.get('current',{}),daily=wx.get('daily',{}),advice='Check forecast rainfall and soil moisture before irrigation. If useful rainfall is expected, reassess the irrigation schedule; avoid irrigating solely from this generic forecast.')
    except Exception as e: return jsonify(error='Weather service is temporarily unavailable. Check your internet connection and try again.'),502
@app.errorhandler(413)
def too_large(e): return jsonify(error='CSV is too large. Maximum upload size is 12 MB.'),413
@app.errorhandler(Exception)
def unhandled(e):
    app.logger.exception(e); return jsonify(error='The server could not complete that request. Check your input and try again.'),500

initialize()
if __name__=='__main__': app.run(host='127.0.0.1',port=5000,debug=False)
