import numpy as np, json, core
from core import *
import oulad_replication as O
X,y,prot,df=O.build(); core.CAT[:]=["Module","Region","Highest Education","Age Band"]
r=Run(X,y,42,features=O.CTX_O+O.FIN_O+O.ACA_O,groups=O.G_O); te=r.te; yt=y[te]; R=r.R_te
q=r.q('te','V3'); fin,aca,low=O.proxies_o(X.iloc[te]); out={}
for nm,pct in {'main':(.15,.05,.05),'tight_fin':(.15,.02,.05),'tight_fin1':(.15,.01,.05),'scarce':(.10,.03,.02),'generous':(.20,.08,.05)}.items():
    caps=r.caps(pct); P=np.argsort(-R,kind='stable')[:caps.sum()]; qP=q[P]; E=eff(qP)
    a,_,_=solve_assign_sparse(R[P,None]*E,caps); g=greedy(R[P],qP,caps); e=expert(R[P],fin[P],caps)
    out[nm]=dict(caps=caps.tolist(),fin_dom=int((qP.argmax(1)==1).sum()),CARE=benefit(yt[P],E,a),Greedy=benefit(yt[P],E,g),Expert=benefit(yt[P],E,e),
                 gain=benefit(yt[P],E,a)/benefit(yt[P],E,g)-1, differ=int((a!=g).sum()))
print(json.dumps(out,indent=1))
d=json.load(open('results/oulad.json')); d['capacity']=out; json.dump(d,open('results/oulad.json','w'),indent=1)
