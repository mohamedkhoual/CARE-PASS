import numpy as np, json
from core import *
X,y,prot=load(); r=Run(X,y,42); te=r.te; yt=y[te]; R=r.R_te; caps=r.caps(); P=np.argsort(-R,kind='stable')[:221]
q=r.q('te','V3'); q1=r.q('te','V1'); qP=q[P]; Xt=X.iloc[te]; fin,aca=proxies(Xt); low=low_approval(Xt)
def regret(W,caps):
    caps=np.array(caps).copy(); a=np.full(len(W),-1); left=set(range(len(W)))
    while left and caps.sum()>0:
        best,bi,bs=-1e9,None,None
        for i in left:
            av=[s for s in range(3) if caps[s]>0]; w=sorted(W[i,av],reverse=True); rg=w[0]-(w[1] if len(w)>1 else 0)
            if rg>best: best,bi,bs=rg,i,av[int(np.argmax(W[i,av]))]
        a[bi]=bs; caps[bs]-=1; left.remove(bi)
    return a
# (1) ILP vs regret across forms/scenarios (re-optimized under each form)
out={}
rng=np.random.default_rng(99)
gaps=[];worse=0;n=0
for form in ['linear','concave','convex','threshold','saturating','interaction']:
    for _ in range(150):
        pr={s:(rng.uniform(.1,.5),rng.uniform(0,.1)) for s in S}
        Es=eff(qP,pr,form,{'tau':rng.uniform(.25,.6),'k':rng.uniform(2,10),'gamma':rng.uniform(.2,1)})
        W=R[P,None]*Es; a,_,obj=solve_assign(W,caps); b=regret(W,caps)
        objr=W[np.arange(221)[b>=0],b[b>=0]].sum()
        gaps.append(100*(obj/objr-1)); worse+= objr<obj-1e-9; n+=1
out['regret_vs_ilp']=dict(n=n,share_regret_suboptimal=worse/n,mean_gap=float(np.mean(gaps)),max_gap=float(np.max(gaps)))
# (2) normalization evaluated with record-based needs (effect depends on observable difficulty, not on q)
def e_record(idx, pr):
    f=fin[idx]; l=low[idx]
    m=np.column_stack([l, f, ~(f|l)]).astype(float)   # aca, fin, ctx (no observable difficulty)
    al=np.array([pr[s][0] for s in S]); de=np.array([pr[s][1] for s in S])
    return de+al*m
res=[]
rng=np.random.default_rng(5)
for _ in range(500):
    pr={s:(rng.uniform(.1,.5),rng.uniform(0,.1)) for s in S}
    Etrue=e_record(P,pr)
    B={}
    for nm,qq in [('V3',qP),('V1',q1[P])]:
        a,_,_=solve_assign(R[P,None]*eff(qq,pr),caps); B['ILP_'+nm]=benefit(yt[P],Etrue,a)
        g=greedy(R[P],qq,caps); B['Greedy_'+nm]=benefit(yt[P],Etrue,g)
    res.append(B)
for k in res[0]: out['record_'+k]=float(np.mean([b[k] for b in res]))
out['record_ILP_V3_beats_V1']=int(sum(b['ILP_V3']>b['ILP_V1'] for b in res))
out['record_Greedy_V3_beats_V1']=int(sum(b['Greedy_V3']>b['Greedy_V1'] for b in res))
out['record_ILP_V3_beats_GreedyV3']=int(sum(b['ILP_V3']>b['Greedy_V3'] for b in res))
print(json.dumps(out,indent=1))
json.dump(out,open('results/improve.json','w'),indent=1)
