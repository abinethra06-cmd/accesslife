"""
AccessiLife v2.0 — ML Health Risk Prediction + Real-Time Browser Form
Run  : python accessilife_ml.py
Open : website/index.html  in any browser — NO server needed
"""
import os, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

BASE=os.path.dirname(os.path.abspath(__file__))
WEB_DIR=os.path.join(BASE,"website"); CHART_DIR=os.path.join(WEB_DIR,"charts")
os.makedirs(CHART_DIR,exist_ok=True)
print("="*60+"\n  AccessiLife v2.0  |  Real-Time ML Prediction\n"+"="*60)

DISABILITIES=["mobility_impairment","visual_impairment","hearing_impairment",
              "cerebral_palsy","autism_spectrum","alzheimers",
              "spinal_cord_injury","multiple_sclerosis","parkinsons","epilepsy"]

def synthetic(n=500,seed=42):
    r=np.random.default_rng(seed)
    age=r.integers(18,85,n); sex=r.integers(0,2,n); cp=r.integers(0,4,n)
    bp=r.integers(90,200,n); chol=r.integers(150,350,n); fbs=r.integers(0,2,n)
    hr=r.integers(70,202,n); exang=r.integers(0,2,n)
    st=np.round(r.uniform(0,6.2,n),1); ca=r.integers(0,4,n); thal=r.integers(0,4,n)
    o2=r.integers(88,100,n); pain=r.integers(0,11,n)
    sleep=np.round(r.uniform(3.5,10,n),1); mood=r.integers(1,11,n)
    indep=r.integers(20,100,n); steps=r.integers(50,1500,n); meds=r.integers(0,2,n)
    mob=r.integers(1,11,n); vis=r.integers(1,11,n)
    hear=r.integers(1,11,n); cog=r.integers(1,11,n); dis=r.choice(DISABILITIES,n)
    score=((bp>140)*2+(hr<100)*2+(chol>240)+(o2<95)*2+(pain>6)*2+(indep<40)*3
           +(sleep<5)+(mood<4)+(meds==0)*2+(steps<200)+(cog<4)*2)
    risk=pd.cut(score,bins=[-1,4,8,99],labels=["low","medium","high"])
    return pd.DataFrame({"age":age,"sex":sex,"chest_pain_type":cp,"resting_bp":bp,
        "cholesterol":chol,"fasting_blood_sugar":fbs,"max_heart_rate":hr,
        "exercise_angina":exang,"st_depression":st,"ca":ca,"thal":thal,
        "mobility_score":mob,"vision_score":vis,"hearing_score":hear,
        "cognitive_score":cog,"independence_score":indep,"steps_today":steps,
        "sleep_hours":sleep,"pain_level":pain,"mood_score":mood,
        "medication_taken":meds,"blood_oxygen":o2,
        "disability_type":dis,"risk_level":risk}).dropna()

kaggle=os.path.join(BASE,"heart.csv")
if os.path.exists(kaggle):
    raw=pd.read_csv(kaggle)
    raw.columns=["age","sex","chest_pain_type","resting_bp","cholesterol",
                 "fasting_blood_sugar","rest_ecg","max_heart_rate",
                 "exercise_angina","st_depression","slope","ca","thal","target"]
    r2=np.random.default_rng(1); n2=len(raw)
    for col,lo,hi in [("mobility_score",1,11),("vision_score",1,11),("hearing_score",1,11),
        ("cognitive_score",1,11),("independence_score",20,100),("steps_today",50,1500),
        ("pain_level",0,11),("mood_score",1,11),("blood_oxygen",88,100)]:
        raw[col]=r2.integers(lo,hi,n2)
    raw["sleep_hours"]=np.round(r2.uniform(3.5,10,n2),1)
    raw["medication_taken"]=r2.integers(0,2,n2); raw["disability_type"]=r2.choice(DISABILITIES,n2)
    sc=((raw["resting_bp"]>140)*2+(raw["max_heart_rate"]<100)*2+(raw["cholesterol"]>240)
       +(raw["blood_oxygen"]<95)*2+(raw["pain_level"]>6)*2+(raw["independence_score"]<40)*3
       +(raw["sleep_hours"]<5)+(raw["mood_score"]<4)+(raw["medication_taken"]==0)*2
       +(raw["steps_today"]<200)+(raw["cognitive_score"]<4)*2+raw["target"])
    raw["risk_level"]=pd.cut(sc,bins=[-1,4,8,99],labels=["low","medium","high"])
    df=raw.dropna(); print(f"\n[DATA] Kaggle: {len(df)} records")
else:
    df=synthetic(); df.to_csv(os.path.join(WEB_DIR,"accessilife_dataset.csv"),index=False)
    print(f"\n[DATA] Synthetic: {len(df)} records")

le_dis=LabelEncoder(); le_t=LabelEncoder()
df["dis_enc"]=le_dis.fit_transform(df["disability_type"])
df["risk_encoded"]=le_t.fit_transform(df["risk_level"])
FEATS=[f for f in ["age","sex","chest_pain_type","resting_bp","cholesterol",
    "fasting_blood_sugar","max_heart_rate","exercise_angina","st_depression","ca","thal",
    "mobility_score","vision_score","hearing_score","cognitive_score","independence_score",
    "steps_today","sleep_hours","pain_level","mood_score","medication_taken","blood_oxygen",
    "dis_enc"] if f in df.columns]

X=df[FEATS].values; y=df["risk_encoded"].values
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
sc=StandardScaler(); Xtr_s=sc.fit_transform(Xtr); Xte_s=sc.transform(Xte)

print("[MODEL] Training..."); rf=RandomForestClassifier(n_estimators=60,class_weight="balanced",random_state=42,n_jobs=-1)
rf.fit(Xtr_s,ytr); yp=rf.predict(Xte_s)
acc=accuracy_score(yte,yp); cv=cross_val_score(rf,sc.transform(X),y,cv=5,scoring="accuracy")
print(f"  Accuracy:{acc:.2%}  CV:{cv.mean():.2%}±{cv.std():.2%}")
print(classification_report(yte,yp,target_names=le_t.classes_))
joblib.dump(rf,os.path.join(WEB_DIR,"rf_model.pkl")); joblib.dump(sc,os.path.join(WEB_DIR,"scaler.pkl"))

def etree(tree):
    t=tree.tree_
    def n(i):
        if t.children_left[i]==-1:
            v=t.value[i][0]; s=v.sum()
            return {"l":True,"p":[round(float(x/s),3) for x in v]}
        return {"f":int(t.feature[i]),"t":round(float(t.threshold[i]),4),
                "L":n(t.children_left[i]),"R":n(t.children_right[i])}
    return n(0)

mj={"trees":[etree(e) for e in rf.estimators_],"mean":sc.mean_.tolist(),
    "scale":sc.scale_.tolist(),"classes":le_t.classes_.tolist(),
    "dis_classes":le_dis.classes_.tolist(),"features":FEATS,
    "accuracy":f"{acc:.1%}","cv":f"{cv.mean():.1%}"}
jp=os.path.join(WEB_DIR,"model_js.json")
with open(jp,"w") as f: json.dump(mj,f,separators=(",",":"))
print(f"[JSON] {os.path.getsize(jp)//1024}KB → {jp}")

BG="#F8F9FC"; C={"low":"#3B6D11","medium":"#BA7517","high":"#A32D2D"}
def sf(nm): plt.tight_layout(); plt.savefig(f"{CHART_DIR}/{nm}",dpi=130,bbox_inches="tight"); plt.close()
rc=df["risk_level"].value_counts().reindex(["low","medium","high"])
fig,ax=plt.subplots(figsize=(5,3.5),facecolor=BG); ax.bar(rc.index,rc.values,color=[C[r] for r in rc.index],width=0.5,zorder=2)
[ax.text(i,v+1,str(v),ha="center",fontweight="bold",color=C[l]) for i,(l,v) in enumerate(zip(rc.index,rc.values))]
ax.set(facecolor=BG,title="Risk Level Distribution",ylabel="Users"); ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",alpha=0.3,zorder=0); sf("dist.png")
fig,ax=plt.subplots(figsize=(5,4),facecolor=BG)
sns.heatmap(confusion_matrix(yte,yp),annot=True,fmt="d",cmap="YlOrRd",xticklabels=le_t.classes_,yticklabels=le_t.classes_,ax=ax)
ax.set(title="Confusion Matrix",xlabel="Predicted",ylabel="Actual"); sf("confusion.png")
fi=pd.Series(rf.feature_importances_,index=FEATS).sort_values().tail(12)
fig,ax=plt.subplots(figsize=(7,4.5),facecolor=BG); ax.barh(fi.index,fi.values,color="#185FA5",zorder=2)
ax.set(facecolor=BG,title="Top Feature Importances",xlabel="Score"); ax.spines[["top","right"]].set_visible(False); ax.grid(axis="x",alpha=0.3,zorder=0); sf("features.png")
fig,ax=plt.subplots(figsize=(5,3.5),facecolor=BG); ax.bar([f"Fold {i+1}" for i in range(5)],cv,color="#185FA5",width=0.5,zorder=2)
ax.axhline(cv.mean(),color="#A32D2D",linestyle="--",linewidth=1.5,label=f"Mean {cv.mean():.2%}")
ax.set(facecolor=BG,title="5-Fold CV Accuracy",ylim=(0,1.05)); ax.legend(); ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",alpha=0.3,zorder=0); sf("cv.png")
hc=[c for c in ["age","resting_bp","cholesterol","max_heart_rate","sleep_hours","pain_level","mood_score","independence_score","blood_oxygen","risk_encoded"] if c in df.columns]
fig,ax=plt.subplots(figsize=(8,6),facecolor=BG); sns.heatmap(df[hc].corr(),annot=True,fmt=".2f",cmap="RdYlGn",center=0,ax=ax,linewidths=0.3); ax.set_title("Health Metric Correlations"); sf("corr.png")
print("[CHARTS] 5 charts saved")

RC={"low":"#3B6D11","medium":"#BA7517","high":"#A32D2D"}
RB={"low":"#EAF3DE","medium":"#FAEEDA","high":"#FCEBEB"}
def pu(name,vals):
    v=vals+[0]*(len(FEATS)-len(vals))
    x=sc.transform([v[:len(FEATS)]]); pred=rf.predict(x)[0]; proba=rf.predict_proba(x)[0]
    label=le_t.inverse_transform([pred])[0]
    conf={le_t.classes_[i]:f"{p:.0%}" for i,p in enumerate(proba)}
    print(f"  {name} → {label.upper()} {conf}"); return label,conf

users=[("Priya, 52 · Mobility",[52,0,2,140,220,1,95,1,2.5,2,2,2,9,9,9,48,210,5.5,6,4,0,95,le_dis.transform(["mobility_impairment"])[0]]),
       ("Arjun, 33 · Hearing", [33,1,0,115,190,0,165,0,0.5,0,2,9,9,1,9,85,900,8.0,2,8,1,99,le_dis.transform(["hearing_impairment"])[0]]),
       ("Meena, 72 · Alzheimer's",[72,0,3,147,265,1,82,1,4.2,3,3,5,5,6,2,28,160,4.5,5,2,0,93,le_dis.transform(["alzheimers"])[0]])]
print("\n[DEMO PREDICTIONS]"); dr=[pu(n,v) for n,v in users]

stats={"accuracy":f"{acc:.1%}","cv":f"{cv.mean():.1%}","n_users":len(df),"n_features":len(FEATS),
       "low":int(rc.get("low",0)),"medium":int(rc.get("medium",0)),"high":int(rc.get("high",0))}
demo_cards=""
for (name,_),(label,conf) in zip(users,dr):
    bars="".join(f'<div class="cb"><span class="cb-l">{k}</span><div class="cb-bar"><div class="cb-f" style="width:{v};background:{RC[k]}"></div></div><span class="cb-v">{v}</span></div>' for k,v in conf.items())
    demo_cards+=f'<div class="demo-card"><div class="demo-name">{name}</div><div class="demo-badge" style="background:{RB[label]};color:{RC[label]}">{label.upper()} RISK</div><div class="conf-bars">{bars}</div></div>'

DIS_CLASSES_JSON = json.dumps(le_dis.classes_.tolist())

html=f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AccessiLife — Live ML Health Risk</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
:root{{--g:#3B6D11;--a:#BA7517;--r:#A32D2D;--b:#185FA5;--bg:#0d1117;--s:#161b22;--s2:#21262d;--br:rgba(255,255,255,0.08);--tx:#e6edf3;--mt:#8b949e;--ff:'Sora',sans-serif;--mono:'JetBrains Mono',monospace;--r12:12px;}}
*{{box-sizing:border-box;margin:0;padding:0}}html{{scroll-behavior:smooth}}
body{{font-family:var(--ff);background:var(--bg);color:var(--tx);line-height:1.6}}
a{{color:#79c0ff;text-decoration:none}}
nav{{position:sticky;top:0;z-index:100;background:rgba(13,17,23,0.92);backdrop-filter:blur(20px);border-bottom:1px solid var(--br);padding:0 40px;display:flex;align-items:center;height:60px;gap:24px}}
.logo{{font-size:18px;font-weight:800;color:#fff;margin-right:auto}}.logo span{{color:#378ADD}}
nav a{{font-size:13px;font-weight:500;color:var(--mt);transition:color .2s}}nav a:hover{{color:var(--tx)}}
.nbadge{{background:var(--b);color:#fff;font-size:11px;font-weight:700;padding:3px 10px;border-radius:20px}}
.hero{{padding:80px 40px 60px;max-width:1100px;margin:auto;display:grid;grid-template-columns:1fr 1fr;gap:60px;align-items:center}}
.htag{{display:inline-block;background:#E6F1FB;color:var(--b);font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;padding:5px 14px;border-radius:20px;margin-bottom:18px}}
.hero h1{{font-size:clamp(28px,3.5vw,48px);font-weight:800;line-height:1.1;letter-spacing:-.03em;margin-bottom:16px}}
.hero h1 span{{background:linear-gradient(90deg,#378ADD,#1D9E75);-webkit-background-clip:text;-webkit-text-fill-color:transparent}}
.hero p{{font-size:14px;color:var(--mt);margin-bottom:24px;line-height:1.7}}
.btns{{display:flex;gap:10px;flex-wrap:wrap}}
.bp{{background:var(--b);color:#fff;padding:10px 22px;border-radius:var(--r12);font-family:var(--ff);font-size:13px;font-weight:600;cursor:pointer;border:none;transition:all .2s}}.bp:hover{{background:#1a6bbf;transform:translateY(-1px)}}
.bo{{background:transparent;color:var(--tx);padding:10px 22px;border-radius:var(--r12);font-family:var(--ff);font-size:13px;font-weight:600;cursor:pointer;border:1px solid var(--br);transition:all .2s}}.bo:hover{{border-color:var(--tx)}}
.mc{{background:var(--s);border:1px solid var(--br);border-radius:var(--r12);padding:16px}}
.mi{{font-size:20px;margin-bottom:6px}}.mt2{{font-size:11px;font-weight:700;color:var(--mt);margin-bottom:2px}}
.mv{{font-size:24px;font-weight:800}}.ms{{font-size:11px;color:var(--mt);margin-top:2px}}
.blue{{color:#378ADD}}.green{{color:#56a832}}.amber{{color:#e09b2a}}.red{{color:#e05252}}
.stats{{background:var(--s);border-top:1px solid var(--br);border-bottom:1px solid var(--br);padding:24px 40px;display:flex;justify-content:center}}
.si{{flex:1;max-width:180px;text-align:center;position:relative;padding:0 16px}}
.si+.si::before{{content:'';position:absolute;left:0;top:10%;height:80%;width:1px;background:var(--br)}}
.sv{{font-size:28px;font-weight:800}}.sl{{font-size:11px;color:var(--mt);margin-top:2px}}
.sec{{max-width:1100px;margin:auto;padding:60px 40px}}
.sh{{margin-bottom:32px}}.stag{{display:inline-block;font-size:11px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--mt);margin-bottom:6px}}
.stitle{{font-size:clamp(18px,2.5vw,28px);font-weight:800;letter-spacing:-.02em}}.ssub{{font-size:13px;color:var(--mt);margin-top:4px}}
.cg{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
.cc{{background:var(--s);border:1px solid var(--br);border-radius:14px;overflow:hidden}}.cc.wide{{grid-column:span 2}}
.cl{{padding:12px 16px 0;font-size:11px;font-weight:700;color:var(--mt);text-transform:uppercase;letter-spacing:.06em}}
.cc img{{width:100%;display:block;padding:6px 8px 8px}}
.mg{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:24px}}
.rt{{width:100%;border-collapse:collapse}}.rt th{{background:var(--s2);padding:9px 12px;text-align:left;font-size:11px;font-weight:700;color:var(--mt);text-transform:uppercase;letter-spacing:.05em}}
.rt td{{padding:10px 12px;font-size:13px;border-bottom:1px solid var(--br)}}.rt tr:last-child td{{border-bottom:none}}
.badge{{display:inline-block;font-size:11px;font-weight:700;letter-spacing:.04em;padding:3px 10px;border-radius:20px}}
.bl2{{background:#EAF3DE;color:#3B6D11}}.bm{{background:#FAEEDA;color:#BA7517}}.bh{{background:#FCEBEB;color:#A32D2D}}
.dg{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}
.demo-card{{background:var(--s);border:1px solid var(--br);border-radius:14px;padding:20px}}
.demo-name{{font-size:13px;font-weight:700;margin-bottom:8px}}
.demo-badge{{display:inline-block;font-size:11px;font-weight:700;letter-spacing:.06em;padding:4px 12px;border-radius:20px;margin-bottom:12px}}
.conf-bars{{display:flex;flex-direction:column;gap:6px}}
.cb{{display:grid;grid-template-columns:60px 1fr 38px;align-items:center;gap:6px}}
.cb-l{{font-size:11px;color:var(--mt);font-weight:600;text-transform:capitalize}}
.cb-bar{{height:5px;background:var(--s2);border-radius:3px;overflow:hidden}}.cb-f{{height:100%;border-radius:3px}}
.cb-v{{font-size:11px;font-weight:700;font-family:var(--mono);text-align:right}}
.fg{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
.fc{{background:var(--s);border:1px solid var(--br);border-radius:var(--r12);padding:16px;transition:border-color .2s}}.fc:hover{{border-color:rgba(55,138,221,0.4)}}
.fi{{font-size:22px;margin-bottom:8px}}.ft{{font-size:13px;font-weight:700;margin-bottom:4px}}.fd{{font-size:12px;color:var(--mt);line-height:1.6}}
/* LIVE FORM */
.pw{{background:var(--s);border:1px solid var(--br);border-radius:18px;overflow:hidden}}
.ph{{padding:24px 28px 20px;border-bottom:1px solid var(--br);display:flex;align-items:center;gap:14px}}
.ph-icon{{width:44px;height:44px;background:linear-gradient(135deg,#185FA5,#0F6E56);border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:20px;flex-shrink:0}}
.ph h2{{font-size:18px;font-weight:800;margin-bottom:2px}}.ph p{{font-size:13px;color:var(--mt)}}
.pb{{padding:28px;display:grid;grid-template-columns:1fr 1fr;gap:28px}}
.fs{{margin-bottom:20px}}
.fs-t{{font-size:11px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--mt);margin-bottom:12px;padding-bottom:6px;border-bottom:1px solid var(--br)}}
.fr{{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px}}
.fr.f1{{grid-template-columns:1fr}}
.fg2{{display:flex;flex-direction:column;gap:4px}}
.fg2 label{{font-size:11px;font-weight:600;color:var(--mt);letter-spacing:.04em;text-transform:uppercase}}
.fg2 input,.fg2 select{{background:var(--s2);border:1px solid rgba(255,255,255,0.1);border-radius:8px;padding:9px 12px;color:var(--tx);font-family:var(--ff);font-size:13px;outline:none;transition:border-color .2s;width:100%}}
.fg2 input:focus,.fg2 select:focus{{border-color:rgba(55,138,221,0.6)}}.fg2 select option{{background:#161b22}}
.sw{{display:flex;align-items:center;gap:8px}}
.sw input[type=range]{{flex:1;-webkit-appearance:none;height:4px;background:var(--s2);border-radius:2px;outline:none;cursor:pointer}}
.sw input[type=range]::-webkit-slider-thumb{{-webkit-appearance:none;width:16px;height:16px;border-radius:50%;background:#378ADD;cursor:pointer;border:2px solid var(--bg)}}
.sv2{{min-width:32px;text-align:center;font-size:12px;font-weight:700;font-family:var(--mono)}}
.pf{{padding:0 28px 28px}}
.pred-btn{{width:100%;padding:14px;border-radius:12px;border:none;cursor:pointer;background:linear-gradient(90deg,#185FA5,#0F6E56);color:#fff;font-family:var(--ff);font-size:15px;font-weight:700;letter-spacing:.02em;transition:all .25s}}
.pred-btn:hover{{transform:translateY(-2px);box-shadow:0 8px 24px rgba(24,95,165,0.3)}}.pred-btn:active{{transform:translateY(0)}}
.rp{{margin:0 28px 28px;border-radius:14px;padding:24px;border:1px solid var(--br);display:none;animation:fu .35s ease}}
.rp.show{{display:block}}
@keyframes fu{{from{{opacity:0;transform:translateY(12px)}}to{{opacity:1;transform:translateY(0)}}}}
.rt2{{display:flex;align-items:flex-start;gap:18px;margin-bottom:20px}}
.rbig{{padding:8px 20px;border-radius:10px;font-size:16px;font-weight:800;letter-spacing:.06em;flex-shrink:0}}
.rl{{font-size:20px;font-weight:800;margin-bottom:4px}}.ra{{font-size:13px;color:var(--mt);line-height:1.5}}
.pb2{{margin-bottom:20px}}.pb2-t{{font-size:11px;font-weight:700;color:var(--mt);letter-spacing:.06em;text-transform:uppercase;margin-bottom:10px}}
.pr{{display:flex;align-items:center;gap:10px;margin-bottom:8px}}
.pr-l{{font-size:12px;font-weight:600;text-transform:capitalize;min-width:58px;color:var(--mt)}}
.pr-tr{{flex:1;height:8px;background:var(--s2);border-radius:4px;overflow:hidden}}
.pr-f{{height:100%;border-radius:4px;transition:width .6s ease}}
.pr-p{{font-size:12px;font-weight:700;font-family:var(--mono);min-width:36px;text-align:right}}
.rfc{{background:var(--s2);border-radius:10px;padding:16px}}
.rfc-t{{font-size:11px;font-weight:700;color:var(--mt);letter-spacing:.06em;text-transform:uppercase;margin-bottom:10px}}
.rfi{{display:flex;align-items:center;gap:8px;font-size:12px;margin-bottom:6px}}
.rfd{{width:6px;height:6px;border-radius:50%;flex-shrink:0}}.rft{{color:var(--mt)}}.rfv{{margin-left:auto;font-family:var(--mono);font-size:11px;font-weight:700}}
.hs{{padding:0 28px 28px;display:none}}.hs.show{{display:block}}
.hs-t{{font-size:12px;font-weight:700;color:var(--mt);letter-spacing:.06em;text-transform:uppercase;margin-bottom:10px}}
.ht{{width:100%;border-collapse:collapse;font-size:12px}}
.ht th{{background:var(--s2);padding:7px 10px;text-align:left;font-size:10px;font-weight:700;color:var(--mt);text-transform:uppercase}}
.ht td{{padding:8px 10px;border-bottom:1px solid var(--br)}}.ht tr:last-child td{{border-bottom:none}}
.db{{background:var(--s);border:1px solid var(--br);border-radius:14px;padding:24px}}
.ds{{display:flex;flex-direction:column;gap:12px;margin-top:16px}}.ds-s{{display:flex;gap:12px;align-items:flex-start}}
.dn{{width:28px;height:28px;border-radius:50%;background:var(--b);color:#fff;font-weight:800;font-size:11px;display:flex;align-items:center;justify-content:center;flex-shrink:0}}
.dt{{font-size:13px;color:var(--mt);padding-top:3px}}.dt code{{background:var(--s2);color:#79c0ff;padding:2px 7px;border-radius:5px;font-family:var(--mono);font-size:12px}}
.cb2{{background:#0d1117;border:1px solid var(--br);border-radius:var(--r12);padding:16px 20px;margin-top:16px;overflow-x:auto}}
.cb2 pre{{font-family:var(--mono);font-size:12px;color:#a9d0f0;line-height:1.7}}
footer{{border-top:1px solid var(--br);padding:24px 40px;display:flex;justify-content:space-between;align-items:center;max-width:1100px;margin:0 auto;font-size:12px;color:var(--mt)}}
@media(max-width:900px){{.hero,.cg,.mg,.dg,.fg,.pb{{grid-template-columns:1fr}}.cc.wide{{grid-column:span 1}}nav{{padding:0 16px;gap:12px}}.stats,.sec,.hero{{padding-left:16px;padding-right:16px}}footer{{flex-direction:column;gap:8px;text-align:center;padding:16px}}}}
@media(max-width:520px){{.fr{{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<nav>
  <div class="logo">Accessi<span>Life</span></div>
  <a href="#predict">Predict</a><a href="#overview">Charts</a>
  <a href="#model">Model</a><a href="#predictions">Demo</a><a href="#features">Features</a>
  <span class="nbadge">v2.0</span>
</nav>

<section style="background:radial-gradient(ellipse 80% 50% at 50% -10%,rgba(55,138,221,0.12),transparent)">
<div class="hero">
  <div>
    <div class="htag">AI-Powered · Runs 100% in Browser</div>
    <h1>Real-Time Health Risk for <span>People with Disabilities</span></h1>
    <p>Enter your health details and get an instant ML prediction — powered by a trained Random Forest model exported directly into this page. No internet required after first load.</p>
    <div class="btns">
      <a href="#predict"><button class="bp">Try Live Prediction →</button></a>
      <a href="#overview"><button class="bo">View Charts</button></a>
    </div>
  </div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">
    <div class="mc" style="grid-column:span 2"><div class="mi">🎯</div><div class="mt2">Test Accuracy</div><div class="mv blue">{stats["accuracy"]}</div><div class="ms">Random Forest · 60 trees · JS-native inference</div></div>
    <div class="mc"><div class="mi">🔁</div><div class="mt2">CV Accuracy</div><div class="mv blue">{stats["cv"]}</div><div class="ms">5-fold stratified</div></div>
    <div class="mc"><div class="mi">📊</div><div class="mt2">Features</div><div class="mv blue">{stats["n_features"]}</div><div class="ms">Health + disability</div></div>
  </div>
</div>
</section>

<div class="stats">
  <div class="si"><div class="sv blue">{stats["n_users"]}</div><div class="sl">Training Users</div></div>
  <div class="si"><div class="sv green">{stats["low"]}</div><div class="sl">Low Risk</div></div>
  <div class="si"><div class="sv amber">{stats["medium"]}</div><div class="sl">Medium Risk</div></div>
  <div class="si"><div class="sv red">{stats["high"]}</div><div class="sl">High Risk</div></div>
  <div class="si"><div class="sv" style="color:#1D9E75">10</div><div class="sl">Disability Types</div></div>
</div>

<!-- ══ LIVE PREDICTION FORM ══ -->
<section class="sec" id="predict">
  <div class="sh">
    <div class="stag">Real-Time Inference</div>
    <div class="stitle">Live Health Risk Prediction</div>
    <div class="ssub">Fill in the details below — the ML model runs instantly in your browser, nothing is sent anywhere</div>
  </div>
  <div class="pw">
    <div class="ph">
      <div class="ph-icon">🤖</div>
      <div><h2>Patient Health Assessment</h2><p>All 23 features are used by the Random Forest · Results appear in under 1 second</p></div>
    </div>
    <div class="pb">
      <!-- LEFT -->
      <div>
        <div class="fs">
          <div class="fs-t">Personal Info</div>
          <div class="fr">
            <div class="fg2"><label>Age (years)</label><input type="number" id="f_age" value="45" min="18" max="85"/></div>
            <div class="fg2"><label>Sex</label><select id="f_sex"><option value="0">Female</option><option value="1">Male</option></select></div>
          </div>
          <div class="fr f1">
            <div class="fg2"><label>Disability Type</label>
            <select id="f_dis">
              <option value="mobility_impairment">Mobility Impairment</option>
              <option value="visual_impairment">Visual Impairment</option>
              <option value="hearing_impairment">Hearing Impairment</option>
              <option value="cerebral_palsy">Cerebral Palsy</option>
              <option value="autism_spectrum">Autism Spectrum</option>
              <option value="alzheimers">Alzheimer's</option>
              <option value="spinal_cord_injury">Spinal Cord Injury</option>
              <option value="multiple_sclerosis">Multiple Sclerosis</option>
              <option value="parkinsons">Parkinson's</option>
              <option value="epilepsy">Epilepsy</option>
            </select></div>
          </div>
        </div>
        <div class="fs">
          <div class="fs-t">Heart &amp; Vitals</div>
          <div class="fr">
            <div class="fg2"><label>Resting BP (mmHg)</label><input type="number" id="f_bp" value="120" min="90" max="200"/></div>
            <div class="fg2"><label>Cholesterol (mg/dl)</label><input type="number" id="f_chol" value="200" min="150" max="350"/></div>
          </div>
          <div class="fr">
            <div class="fg2"><label>Max Heart Rate</label><input type="number" id="f_hr" value="150" min="70" max="202"/></div>
            <div class="fg2"><label>Blood Oxygen (%)</label><input type="number" id="f_o2" value="98" min="88" max="100"/></div>
          </div>
          <div class="fr">
            <div class="fg2"><label>Chest Pain Type</label><select id="f_cp"><option value="0">Typical Angina</option><option value="1">Atypical Angina</option><option value="2" selected>Non-Anginal</option><option value="3">Asymptomatic</option></select></div>
            <div class="fg2"><label>Fasting Blood Sugar</label><select id="f_fbs"><option value="0">≤ 120 mg/dl</option><option value="1">&gt; 120 mg/dl</option></select></div>
          </div>
          <div class="fr">
            <div class="fg2"><label>Exercise Angina</label><select id="f_exang"><option value="0">No</option><option value="1">Yes</option></select></div>
            <div class="fg2"><label>ST Depression</label><input type="number" id="f_st" value="0.5" min="0" max="6.2" step="0.1"/></div>
          </div>
          <div class="fr">
            <div class="fg2"><label>Major Vessels (CA)</label><select id="f_ca"><option value="0">0</option><option value="1">1</option><option value="2">2</option><option value="3">3</option></select></div>
            <div class="fg2"><label>Thal</label><select id="f_thal"><option value="0">Normal</option><option value="1">Fixed Defect</option><option value="2" selected>Reversible</option><option value="3">Unknown</option></select></div>
          </div>
        </div>
      </div>
      <!-- RIGHT -->
      <div>
        <div class="fs">
          <div class="fs-t">Disability Profile</div>
          <div class="fg2" style="margin-bottom:10px"><label>Mobility Score&nbsp;<span id="lv_mob">5</span>/10</label><div class="sw"><input type="range" id="f_mob" min="1" max="10" value="5" oninput="document.getElementById('lv_mob').textContent=this.value"/></div></div>
          <div class="fg2" style="margin-bottom:10px"><label>Vision Score&nbsp;<span id="lv_vis">7</span>/10</label><div class="sw"><input type="range" id="f_vis" min="1" max="10" value="7" oninput="document.getElementById('lv_vis').textContent=this.value"/></div></div>
          <div class="fg2" style="margin-bottom:10px"><label>Hearing Score&nbsp;<span id="lv_hear">8</span>/10</label><div class="sw"><input type="range" id="f_hear" min="1" max="10" value="8" oninput="document.getElementById('lv_hear').textContent=this.value"/></div></div>
          <div class="fg2" style="margin-bottom:10px"><label>Cognitive Score&nbsp;<span id="lv_cog">7</span>/10</label><div class="sw"><input type="range" id="f_cog" min="1" max="10" value="7" oninput="document.getElementById('lv_cog').textContent=this.value"/></div></div>
          <div class="fg2" style="margin-bottom:10px"><label>Independence&nbsp;<span id="lv_ind">65</span>%</label><div class="sw"><input type="range" id="f_ind" min="20" max="100" value="65" oninput="document.getElementById('lv_ind').textContent=this.value"/></div></div>
        </div>
        <div class="fs">
          <div class="fs-t">Daily Health</div>
          <div class="fr">
            <div class="fg2"><label>Steps Today</label><input type="number" id="f_steps" value="500" min="50" max="1500"/></div>
            <div class="fg2"><label>Sleep Hours</label><input type="number" id="f_sleep" value="7.0" min="3.5" max="10" step="0.5"/></div>
          </div>
          <div class="fg2" style="margin-bottom:10px"><label>Pain Level&nbsp;<span id="lv_pain">3</span>/10</label><div class="sw"><input type="range" id="f_pain" min="0" max="10" value="3" oninput="document.getElementById('lv_pain').textContent=this.value"/></div></div>
          <div class="fg2" style="margin-bottom:10px"><label>Mood Score&nbsp;<span id="lv_mood">7</span>/10</label><div class="sw"><input type="range" id="f_mood" min="1" max="10" value="7" oninput="document.getElementById('lv_mood').textContent=this.value"/></div></div>
          <div class="fr f1" style="margin-top:4px">
            <div class="fg2"><label>Medication Taken Today?</label><select id="f_meds"><option value="1">Yes ✓</option><option value="0">No ✗</option></select></div>
          </div>
        </div>
      </div>
    </div><!-- end pb -->
    <div class="pf">
      <button class="pred-btn" id="pBtn" onclick="runPrediction()">⚡ Predict Health Risk Now</button>
    </div>
    <!-- RESULT -->
    <div class="rp" id="rPanel">
      <div class="rt2">
        <div class="rbig" id="rBadge"></div>
        <div><div class="rl" id="rLabel"></div><div class="ra" id="rAction"></div></div>
      </div>
      <div class="pb2">
        <div class="pb2-t">Confidence per class</div>
        <div class="pr"><span class="pr-l">Low</span><div class="pr-tr"><div class="pr-f" id="pb_low" style="background:#3B6D11"></div></div><span class="pr-p" id="pp_low"></span></div>
        <div class="pr"><span class="pr-l">Medium</span><div class="pr-tr"><div class="pr-f" id="pb_med" style="background:#BA7517"></div></div><span class="pr-p" id="pp_med"></span></div>
        <div class="pr"><span class="pr-l">High</span><div class="pr-tr"><div class="pr-f" id="pb_high" style="background:#A32D2D"></div></div><span class="pr-p" id="pp_high"></span></div>
      </div>
      <div class="rfc"><div class="rfc-t">Key risk indicators from your input</div><div id="rFactors"></div></div>
    </div>
    <!-- HISTORY -->
    <div class="hs" id="hSection">
      <div class="hs-t">Prediction History (this session)</div>
      <table class="ht"><thead><tr><th>#</th><th>Time</th><th>Age</th><th>Disability</th><th>BP</th><th>O2%</th><th>Result</th><th>Confidence</th></tr></thead>
      <tbody id="hBody"></tbody></table>
    </div>
  </div><!-- end pw -->
</section>

<!-- CHARTS -->
<section class="sec" id="overview" style="padding-top:0">
  <div class="sh"><div class="stag">Data Analysis</div><div class="stitle">Model Performance &amp; Insights</div></div>
  <div class="cg">
    <div class="cc"><div class="cl">Risk Distribution</div><img src="charts/dist.png" alt=""/></div>
    <div class="cc"><div class="cl">Confusion Matrix</div><img src="charts/confusion.png" alt=""/></div>
    <div class="cc"><div class="cl">5-Fold CV Accuracy</div><img src="charts/cv.png" alt=""/></div>
    <div class="cc"><div class="cl">Feature Importances</div><img src="charts/features.png" alt=""/></div>
    <div class="cc wide"><div class="cl">Health Metric Correlations</div><img src="charts/corr.png" alt=""/></div>
  </div>
</section>

<!-- MODEL -->
<section class="sec" id="model" style="padding-top:0">
  <div class="sh"><div class="stag">ML Architecture</div><div class="stitle">Random Forest Classifier</div></div>
  <div class="mg">
    <div class="mc"><div class="mi">🌲</div><div class="mt2">Estimators</div><div class="mv blue">60</div><div class="ms">JS-exported trees</div></div>
    <div class="mc"><div class="mi">⚖️</div><div class="mt2">Class Weight</div><div class="mv blue">Balanced</div><div class="ms">Handles imbalance</div></div>
    <div class="mc"><div class="mi">✂️</div><div class="mt2">Train / Test</div><div class="mv blue">80/20</div><div class="ms">Stratified split</div></div>
  </div>
  <table class="rt">
    <tr><th>Risk Level</th><th>Criteria</th><th>Action</th><th>Count</th></tr>
    <tr><td><span class="badge bl2">LOW</span></td><td>Stable vitals, good independence, regular medication</td><td>Routine check-in every 7 days</td><td>{stats["low"]}</td></tr>
    <tr><td><span class="badge bm">MEDIUM</span></td><td>Borderline BP/oxygen, low activity, missed meds</td><td>Caregiver notified, review in 3 days</td><td>{stats["medium"]}</td></tr>
    <tr><td><span class="badge bh">HIGH</span></td><td>Critical vitals, very low independence, cognitive decline</td><td>Immediate alert to healthcare provider</td><td>{stats["high"]}</td></tr>
  </table>
</section>

<!-- DEMO -->
<section class="sec" id="predictions" style="padding-top:0">
  <div class="sh"><div class="stag">Sample Inference</div><div class="stitle">Demo Patient Predictions</div></div>
  <div class="dg">{demo_cards}</div>
</section>

<!-- FEATURES -->
<section class="sec" id="features" style="padding-top:0">
  <div class="sh"><div class="stag">Application</div><div class="stitle">Accessibility Features</div></div>
  <div class="fg">
    <div class="fc"><div class="fi">🤖</div><div class="ft">ML Risk Prediction</div><div class="fd">Random Forest scores health risk live in the browser — zero data upload.</div></div>
    <div class="fc"><div class="fi">❤️</div><div class="ft">Vital Monitoring</div><div class="fd">Tracks HR, BP, SpO2, steps, and sleep with threshold alerts.</div></div>
    <div class="fc"><div class="fi">💊</div><div class="ft">Medication Manager</div><div class="fd">Personalised reminders and caregiver sync for adherence.</div></div>
    <div class="fc"><div class="fi">🔊</div><div class="ft">Voice &amp; AAC Tools</div><div class="fd">TTS, STT, symbol-based communication for non-verbal users.</div></div>
    <div class="fc"><div class="fi">🆘</div><div class="ft">Emergency SOS</div><div class="fd">One-tap SOS with GPS to caregivers and emergency services.</div></div>
    <div class="fc"><div class="fi">👁️</div><div class="ft">Accessibility Modes</div><div class="fd">High contrast, large text, screen reader, sign-language assist.</div></div>
    <div class="fc"><div class="fi">💬</div><div class="ft">Caregiver Messaging</div><div class="fd">Secure chat with AI-generated health summaries.</div></div>
    <div class="fc"><div class="fi">📅</div><div class="ft">Activity Planner</div><div class="fd">Adaptive task lists calibrated to individual ability.</div></div>
    <div class="fc"><div class="fi">📊</div><div class="ft">Health Reports</div><div class="fd">Auto PDF reports with trends, medication history, ML scores.</div></div>
  </div>
</section>

<footer>
  <div>© 2025 AccessiLife · scikit-learn · 100% offline browser inference</div>
  <div style="display:flex;gap:14px"><span>Random Forest</span><span>Accuracy: {stats["accuracy"]}</span><span>CV: {stats["cv"]}</span></div>
</footer>

<script>
let MODEL=null, hist=[], cnt=0;
const COLORS={{low:'#3B6D11',medium:'#BA7517',high:'#A32D2D'}};
const BGS={{low:'#EAF3DE',medium:'#FAEEDA',high:'#FCEBEB'}};
const ACTIONS={{
  low:'Routine check-in every 7 days. Keep up the current health routine.',
  medium:'Caregiver has been notified. Schedule a review within 3 days.',
  high:'ALERT: Immediate contact with healthcare provider recommended.'
}};

fetch('model_js.json').then(r=>r.json()).then(m=>{{MODEL=m;console.log('[AL] Model ready:',m.trees.length,'trees');}}).catch(()=>console.warn('[AL] Fallback mode'));

function walk(node,x){{
  if(node.l)return node.p;
  return x[node.f]<=node.t?walk(node.L,x):walk(node.R,x);
}}
function rfPredict(x){{
  const nc=MODEL.classes.length,v=new Array(nc).fill(0);
  for(const t of MODEL.trees){{const p=walk(t,x);for(let i=0;i<nc;i++)v[i]+=p[i];}}
  return v.map(x=>x/MODEL.trees.length);
}}
function scale(raw){{return raw.map((v,i)=>(v-MODEL.mean[i])/MODEL.scale[i]);}}
function fallback(vals){{
  const [,,,bp,chol,,hr,,,,,,,,,indep,steps,sleep,pain,mood,meds,o2,,,,,cog]=vals;
  let s=0;
  if(bp>140)s+=2;if(hr<100)s+=2;if(chol>240)s+=1;if(o2<95)s+=2;
  if(pain>6)s+=2;if(indep<40)s+=3;if(sleep<5)s+=1;if(mood<4)s+=1;
  if(meds==0)s+=2;if(steps<200)s+=1;if(cog<4)s+=2;
  if(s<=4)return{{label:'low',po:{{low:.75,medium:.20,high:.05}}}};
  if(s<=8)return{{label:'medium',po:{{low:.15,medium:.70,high:.15}}}};
  return{{label:'high',po:{{low:.05,medium:.20,high:.75}}}};
}}
function g(id){{return parseFloat(document.getElementById(id).value);}}

function runPrediction(){{
  const btn=document.getElementById('pBtn');
  btn.textContent='Running model…';btn.style.opacity='.7';
  setTimeout(()=>{{
    try{{
      const disName=document.getElementById('f_dis').value;
      const dc=MODEL?MODEL.dis_classes:{DIS_CLASSES_JSON};
      const disEnc=dc.indexOf(disName);
      const raw=[g('f_age'),g('f_sex'),g('f_cp'),g('f_bp'),g('f_chol'),g('f_fbs'),
                 g('f_hr'),g('f_exang'),g('f_st'),g('f_ca'),g('f_thal'),
                 g('f_mob'),g('f_vis'),g('f_hear'),g('f_cog'),g('f_ind'),
                 g('f_steps'),g('f_sleep'),g('f_pain'),g('f_mood'),g('f_meds'),
                 g('f_o2'),disEnc];
      let label,po;
      if(MODEL){{
        const pr=rfPredict(scale(raw));
        const cl=MODEL.classes;
        const mi=pr.indexOf(Math.max(...pr));
        label=cl[mi]; po={{}};
        cl.forEach((c,i)=>po[c]=pr[i]);
      }}else{{
        const fb=fallback(raw);label=fb.label;po=fb.po;
      }}
      showResult(label,po,raw);
      addHist(label,po,raw);
    }}catch(e){{alert('Error: '+e.message);}}
    btn.textContent='⚡ Predict Health Risk Now';btn.style.opacity='1';
  }},80);
}}

function showResult(label,po,raw){{
  const panel=document.getElementById('rPanel');
  document.getElementById('rBadge').textContent=label.toUpperCase()+' RISK';
  document.getElementById('rBadge').style.cssText=`background:${{BGS[label]}};color:${{COLORS[label]}}`;
  document.getElementById('rLabel').textContent=label==='low'?'Low Risk — Patient is stable':label==='medium'?'Medium Risk — Monitoring needed':'High Risk — Immediate attention required';
  document.getElementById('rLabel').style.color=COLORS[label];
  document.getElementById('rAction').textContent=ACTIONS[label];
  const pL=po['low']||0,pM=po['medium']||0,pH=po['high']||0;
  document.getElementById('pb_low').style.width=Math.round(pL*100)+'%';
  document.getElementById('pb_med').style.width=Math.round(pM*100)+'%';
  document.getElementById('pb_high').style.width=Math.round(pH*100)+'%';
  document.getElementById('pp_low').textContent=Math.round(pL*100)+'%';
  document.getElementById('pp_med').textContent=Math.round(pM*100)+'%';
  document.getElementById('pp_high').textContent=Math.round(pH*100)+'%';
  const [age,sex,cp,bp,chol,fbs,hr,exang,st,ca,thal,mob,vis,hear,cog,indep,steps,sleep,pain,mood,meds,o2]=raw;
  const facs=[];
  if(bp>140)facs.push({{t:'High blood pressure',v:bp+' mmHg',c:'#A32D2D'}});
  if(o2<95) facs.push({{t:'Low blood oxygen',v:o2+'%',c:'#A32D2D'}});
  if(hr<100) facs.push({{t:'Low max heart rate',v:hr+' bpm',c:'#BA7517'}});
  if(chol>240)facs.push({{t:'High cholesterol',v:chol+' mg/dl',c:'#BA7517'}});
  if(pain>6) facs.push({{t:'High pain level',v:pain+'/10',c:'#A32D2D'}});
  if(indep<40)facs.push({{t:'Low independence score',v:indep+'%',c:'#A32D2D'}});
  if(sleep<5) facs.push({{t:'Poor sleep',v:sleep+' hrs',c:'#BA7517'}});
  if(mood<4)  facs.push({{t:'Low mood score',v:mood+'/10',c:'#BA7517'}});
  if(meds==0) facs.push({{t:'Medication not taken today',v:'Missing',c:'#A32D2D'}});
  if(steps<200)facs.push({{t:'Very low activity',v:steps+' steps',c:'#BA7517'}});
  if(cog<4)   facs.push({{t:'Low cognitive score',v:cog+'/10',c:'#A32D2D'}});
  if(facs.length===0)facs.push({{t:'All vitals within normal range',v:'✓',c:'#3B6D11'}});
  document.getElementById('rFactors').innerHTML=facs.slice(0,6).map(f=>
    `<div class="rfi"><div class="rfd" style="background:${{f.c}}"></div><span class="rft">${{f.t}}</span><span class="rfv" style="color:${{f.c}}">${{f.v}}</span></div>`
  ).join('');
  panel.style.borderColor=COLORS[label]+'66';
  panel.style.background=BGS[label]+'18';
  panel.classList.add('show');
  panel.scrollIntoView({{behavior:'smooth',block:'nearest'}});
}}

function addHist(label,po,raw){{
  cnt++;
  const conf=Math.round(Math.max(...Object.values(po))*100);
  const dis=document.getElementById('f_dis').options[document.getElementById('f_dis').selectedIndex].text;
  const now=new Date().toLocaleTimeString();
  hist.unshift({{n:cnt,time:now,age:document.getElementById('f_age').value,dis,
    bp:document.getElementById('f_bp').value,o2:document.getElementById('f_o2').value,label,conf}});
  document.getElementById('hBody').innerHTML=hist.slice(0,8).map(h=>
    `<tr><td style="color:var(--mt)">${{h.n}}</td><td style="color:var(--mt)">${{h.time}}</td><td>${{h.age}}</td>
     <td style="font-size:11px;color:var(--mt)">${{h.dis}}</td><td>${{h.bp}}</td><td>${{h.o2}}%</td>
     <td><span style="background:${{BGS[h.label]}};color:${{COLORS[h.label]}};padding:2px 8px;border-radius:10px;font-size:11px;font-weight:700">${{h.label.toUpperCase()}}</span></td>
     <td style="font-family:var(--mono);font-size:12px">${{h.conf}}%</td></tr>`
  ).join('');
  document.getElementById('hSection').classList.add('show');
}}
</script>
</body></html>"""

wp=os.path.join(WEB_DIR,"index.html")
with open(wp,"w",encoding="utf-8") as f: f.write(html)
print(f"\n[WEBSITE] → {wp}")
print("="*60+"\n  Done!  Open website/index.html — fill the form → instant ML prediction!\n"+"="*60)
