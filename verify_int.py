import numpy as np
from core import *
X,y,prot=load(); maxdev=0; n=0
def chk(W,caps):
    global maxdev,n
    a,dev,_=solve_assign(W,caps); maxdev=max(maxdev,dev); n+=1; return a
r=Run(X,y,42); R=r.R_te; caps=r.caps(); P=np.argsort(-R,kind='stable')[:221]; q=r.q('te','V3')
qP=q[P]; E=eff(qP); a0=chk(R[P,None]*E,caps)
perm=np.random.default_rng(1).permutation(221); ap=chk((R[P,None]*E)[perm],caps)
print('perm same', (ap==a0[perm]).all())
rng=np.random.default_rng(7)
for b in range(1000):
    idx=rng.integers(0,885,885); Pb=idx[np.argsort(-R[idx],kind='stable')[:221]]; chk(R[Pb,None]*eff(q[Pb]),caps)
rng=np.random.default_rng(3)
for s in range(4500):
    pr={k:(rng.uniform(.1,.5),rng.uniform(-0.05,.1)) for k in S}
    form=['linear','concave','convex','threshold','saturating','interaction'][s%6]
    chk(R[P,None]*eff(qP,pr,form,{'tau':rng.uniform(.25,.6),'k':rng.uniform(2,10),'gamma':rng.uniform(.2,1)}),caps)
for sd in range(100,110):
    rr=Run(X,y,sd); Rr=rr.R_te; Pr=np.argsort(-Rr,kind='stable')[:221]; chk(Rr[Pr,None]*eff(rr.q('te','V3')[Pr]),rr.caps())
print('solves',n,'max deviation',maxdev)
