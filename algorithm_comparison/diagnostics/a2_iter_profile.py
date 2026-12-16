"""Plan sec. 50.88: where the evaluations of the tempering go (2 starts; per stage: evaluations spent, and needed to get
within 1e-2, 1e-3, 1e-4 nats of the stage end). Usage: a2_iter_profile.py DATASET SEED K OUT.json (15 features)"""
import sys, time, json; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, a2_exact as a
from scipy.optimize import minimize
ds,seed,K=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); em=a.em
Xs,y,sigma,G,cols,_=a.design(ds,seed,3); p=Xs.shape[1]; om=5/p
ex=em.exact_posterior(Xs,y,sigma,a.TAU,om); M=ex["masks"].astype(float); lp=ex["logprob"]
rng=np.random.default_rng((50081,seed,len(ds),3)); rand=[np.concatenate([rng.normal(0,2,K*p),np.zeros(K)]) for _ in range(5)]
tgt,ell=a.temper_path(lp,M,om,"whole"); out=[]
for i in (0,1):
    z,t=rand[i],a.T0; n=0
    while True:
        T=tgt(t); tr=[]; ev=[0]
        def f(x):
            ev[0]+=1; return a.a2_obj(x,M,T,K)
        F0=f(z)[0]
        r=minimize(f,z,jac=True,method="L-BFGS-B",bounds=[(-25,25)]*(K*p)+[(-40,40)]*K,callback=lambda intermediate_result: tr.append((ev[0],float(intermediate_result.fun))),
                   options=dict(maxiter=3000,maxfun=12000,ftol=1e-13,gtol=1e-9))
        need=lambda e: next((k for k,v in tr if v<=r.fun+e),ev[0])
        out.append(dict(ds=ds,seed=seed,K=K,start=i,stage=n,t=t,ev=ev[0],nit=int(r.nit),fall=F0-float(r.fun),e2=need(1e-2),e3=need(1e-3),e4=need(1e-4),hitmax=bool(r.nit>=3000)))
        z=r.x; n+=1
        if t>=1: break
        t=a.next_t(a.log_q(z,M,K),ell,t)
json.dump(out,open(sys.argv[4],"w"))
