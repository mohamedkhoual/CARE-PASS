import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from core import *
from sklearn.metrics import brier_score_loss
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times","DejaVu Serif"],"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
X,y,prot=load(); r=Run(X,y,42); yt=y[r.te]
def ece(y_,p,b=10):
    e=0;ed=np.linspace(0,1,b+1)
    for k in range(b):
        m=(p>=ed[k])&((p<ed[k+1]) if k<b-1 else (p<=ed[k+1]))
        if m.sum(): e+=m.mean()*abs(y_[m].mean()-p[m].mean())
    return e
def curve(p,b=10):
    ed=np.linspace(0,1,b+1); xs=[];ys=[];ns=[]
    for k in range(b):
        m=(p>=ed[k])&((p<ed[k+1]) if k<b-1 else (p<=ed[k+1]))
        if m.sum()>=5: xs.append(p[m].mean()); ys.append(yt[m].mean()); ns.append(m.sum())
    return np.array(xs),np.array(ys),np.array(ns)
out=dict(raw_ece=ece(yt,r.p_te),cal_ece=ece(yt,r.R_te),raw_brier=brier_score_loss(yt,r.p_te),cal_brier=brier_score_loss(yt,r.R_te))
fig,(a,b)=plt.subplots(1,2,figsize=(6.6,2.8),gridspec_kw={'width_ratios':[1.3,1]})
a.plot([0,1],[0,1],ls='--',color='grey',lw=0.8,label='Perfect calibration')
for p,lab,c,mk in [(r.p_te,f"Uncalibrated (ECE {out['raw_ece']:.3f})",'#7f7f7f','s'),(r.R_te,f"Isotonic (ECE {out['cal_ece']:.3f})",'#1f4e8c','o')]:
    xs,ys,ns=curve(p); a.plot(xs,ys,marker=mk,color=c,lw=1.2,ms=4,label=lab)
a.set_xlabel('Mean predicted dropout probability'); a.set_ylabel('Observed dropout rate'); a.set_xlim(0,1); a.set_ylim(0,1)
a.legend(frameon=False,fontsize=7,loc='upper left'); a.set_title('(a) Reliability diagram (test partition)',fontsize=9,style='italic',loc='left')
b.hist([r.R_te[yt==0],r.R_te[yt==1]],bins=20,range=(0,1),stacked=True,color=['#c8c8c8','#1f4e8c'],edgecolor='white',label=['Non-dropouts','Dropouts'])
b.set_xlabel('Calibrated risk $\\hat R_i$'); b.set_ylabel('Students'); b.legend(frameon=False,fontsize=7)
b.set_title('(b) Distribution of calibrated risk',fontsize=9,style='italic',loc='left')
fig.tight_layout(); fig.savefig('figs/fig5_calibration.pdf',bbox_inches='tight'); fig.savefig('figs/fig5_calibration.png',dpi=600,bbox_inches='tight')
json.dump(out,open('results/calibration.json','w'),indent=1); print(out)
