from __future__ import annotations

import numpy as np


def population_stability_index(reference, current, bins=10, epsilon=1e-6):
    ref=np.asarray(reference,dtype=float); cur=np.asarray(current,dtype=float)
    ref=ref[np.isfinite(ref)]; cur=cur[np.isfinite(cur)]
    if len(ref)<10 or len(cur)<10: raise ValueError('São necessárias pelo menos 10 observações em cada amostra.')
    edges=np.unique(np.quantile(ref,np.linspace(0,1,bins+1)))
    if len(edges)<3: return {'psi':0.0,'status':'insufficient_variation','bins':len(edges)-1}
    edges[0]=min(edges[0],ref.min(),cur.min())-1e-9; edges[-1]=max(edges[-1],ref.max(),cur.max())+1e-9
    r=np.histogram(ref,bins=edges)[0]/len(ref); c=np.histogram(cur,bins=edges)[0]/len(cur)
    r=np.clip(r,epsilon,None); c=np.clip(c,epsilon,None)
    psi=float(np.sum((c-r)*np.log(c/r)))
    status='stable' if psi<0.1 else ('moderate_drift' if psi<0.25 else 'significant_drift')
    return {'psi':psi,'status':status,'bins':len(r)}
