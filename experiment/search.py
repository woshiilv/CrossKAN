"""Python rendition of Xiao et al.'s function-evaluation ALA, with an exact FE cap including initialization.
Reference: https://github.com/StevenShaw98/Artificial-Lemming-Algorithm/tree/c1f9e0d8d61b84ed51427faa9c897e7928f34824
"""
import math
import numpy as np
def optimize(f,seed,budget,method):
    rng=np.random.default_rng(seed);lo=np.array([.0001,32,32]);hi=np.array([.01,128,128]);n=10
    if budget<n:raise ValueError("Budget must include 10 initial candidates")
    x=rng.uniform(lo,hi,size=(n,3));loss=np.array([f(v) for v in x]);fe=n
    beta=1.5
    sigma=(math.gamma(1+beta)*math.sin(math.pi*beta/2)/(math.gamma((1+beta)/2)*beta*2**((beta-1)/2)))**(1/beta)
    while fe<budget:
        best=x[np.argmin(loss)].copy();bm=rng.normal(size=x.shape);flag=rng.choice([-1,1]);theta=2*math.atan(1-fe/budget);proposals=[]
        for i in range(min(n,budget-fe)):
            energy=2*(-np.log(max(rng.random(),1e-15)))*theta
            if method=="random":v=rng.uniform(lo,hi)
            elif energy>1:
                peer=x[rng.integers(n)]
                if rng.random()<.3:
                    r=2*rng.random(3)-1;v=best+flag*bm[i]*(r*(best-x[i])+(1-r)*(x[i]-peer))
                else:v=x[i]+flag*rng.random()*(1+np.sin(.5*fe))*(best-peer)
            elif rng.random()<.5:
                angle=2*np.pi*rng.random();radius=np.linalg.norm(best-x[i]);v=best+flag*x[i]*radius*(np.sin(angle)+np.cos(angle))*rng.random()
            else:
                g=2*np.sign(rng.random()-.5)*(1-fe/budget)
                levy=sigma*rng.normal(size=3)/np.maximum(np.abs(rng.normal(size=3)),1e-15)**(1/beta)
                v=best+flag*g*levy*(best-x[i])
            proposals.append(np.clip(v,lo,hi))
        for i,v in enumerate(proposals):
            value=f(v);fe+=1
            if value<loss[i]:loss[i]=value;x[i]=v
    i=np.argmin(loss);v=x[i]
    return dict(learning_rate=float(v[0]),dimension=int(np.rint(v[1])),width=int(np.rint(v[2])),best_validation_mse=float(loss[i]))
