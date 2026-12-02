"""Formal tests (Wilcoxon + Holm, sign tests) and cross-model check of the need profile (Random forest + TreeSHAP)."""
import json, numpy as np, core
from core import *
from scipy.stats import wilcoxon, binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
import shap
D=json.load(open('results/results.json')); out={}
# 1) Wilcoxon signed-rank over the 10 repeated splits, Holm correction
rep=D['repeated']; ps={}
for k in ['Greedy','Expert','Random']:
    a=np.array([r['CARE'] for r in rep]); b=np.array([r[k] for r in rep])
    ps[k]=wilcoxon(a,b,alternative='greater').pvalue
order=sorted(ps,key=ps.get); m=len(order); holm={}; prev=0
for j,k in enumerate(order):
    adj=min(1,(m-j)*ps[k]); prev=max(prev,adj); holm[k]=prev
out['wilcoxon_splits']={k:dict(p=float(ps[k]),p_holm=float(holm[k])) for k in ps}
# 2) exact sign tests on scenarios / bootstrap
out['sign_tests']={'scenarios_reopt_500':binomtest(500,500,0.5,alternative='greater').pvalue,
                   'mechanisms_fixed_4486_of_4500':binomtest(4486,4500,0.5,alternative='greater').pvalue,
                   'oulad_boot_490_of_500':binomtest(490,500,0.5,alternative='greater').pvalue}
O=json.load(open('results/oulad.json')); og=[r['CARE']-r['Greedy'] for r in O['repeated']]
out['oulad_wilcoxon_5splits']=float(wilcoxon(og,alternative='greater').pvalue)
# 3) cross-model check: random forest + isotonic + TreeSHAP
X,y,prot=load(); r=Run(X,y,42)
rf=RandomForestClassifier(n_estimators=300,min_samples_leaf=5,max_features='sqrt',random_state=42,n_jobs=4).fit(r.Mtr,y[r.tr])
iso=IsotonicRegression(out_of_bounds='clip',y_min=0,y_max=1).fit(rf.predict_proba(r.Mva)[:,1],y[r.va])
R=iso.predict(rf.predict_proba(r.Mte)[:,1]); yt=y[r.te]
ex=shap.TreeExplainer(rf)
def src(M):
    sv=ex.shap_values(M,check_additivity=False)
    sv=sv[...,1] if np.ndim(sv)==3 else sv[1]
    srcs=list(dict.fromkeys(r.enc.src)); sa=np.array(r.enc.src)
    import pandas as pd
    return pd.DataFrame(np.column_stack([sv[:,sa==s].sum(1) for s in srcs]),columns=srcs)
rng=np.random.default_rng(0); sub=rng.choice(len(r.tr),800,replace=False)
Btr=raw_intensity(src(r.Mtr[sub]),r.g); Bte=raw_intensity(src(r.Mte),r.g); mu=Btr.mean().to_dict()
fin,aca=proxies(X.iloc[r.te]); k=int(round(.3*len(R))); idx=np.argsort(-R,kind='stable')[:k]
qx=r.q('te','V3')
res=dict(auc=roc_auc_score(yt,R), mu=mu)
for v in ['V1','V3']:
    q=profile(Bte,mu,v); res[v]={kk:float(x) for kk,x in need_accuracy(q,fin,aca,idx).items()}
q3=profile(Bte,mu,'V3'); idx_x=np.argsort(-r.R_te,kind='stable')[:k]
res['dom_agree_with_xgb_top30']=float((q3.argmax(1)[idx_x]==qx.argmax(1)[idx_x]).mean())
caps=r.caps(); P=np.argsort(-R,kind='stable')[:caps.sum()]; E=eff(q3[P])
a,_,_=solve_assign(R[P,None]*E,caps); g=greedy(R[P],q3[P],caps); e=expert(R[P],fin[P],caps)
res['B']=dict(CARE=benefit(yt[P],E,a),Greedy=benefit(yt[P],E,g),Expert=benefit(yt[P],E,e)); res['gain_greedy']=res['B']['CARE']/res['B']['Greedy']-1
res['cov']=float(yt[P].sum()/yt.sum())
out['rf']=res
json.dump(out,open('results/extra2.json','w'),indent=1,default=float); print(json.dumps(out,indent=1,default=float))
