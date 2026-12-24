"""P113 evaluator only. Two order notions, AP loss is charged at FP ranks."""
import numpy as np
from numba import njit
MODES=('CLIP','FP','Qproj','B9','B10','A11','QM','Q10','P10','QA11','PA11','QK','QV','PK','PV','B8')
@njit
def trace(raw,rel,x,r,order):
    y=np.zeros((3,40,8),np.float64)
    R=rel.sum()
    for i in range(len(rel)):
        if not rel[i]:continue
        h=r[1,i]
        b=0 if h<=200 else (1 if h<=1000 else 2)
        w=1./(R*h)
        for k in range(h-1):
            j=order[k]
            if rel[j]:continue
            z=y[b]
            z[0,0]+=1
            z[0,1]+=w
            if r[2,i]>r[2,j] and r[6,i]>r[6,j]:
                z[0,2]+=1
                z[0,3]+=w
            if x[1,i]>=x[1,j] or x[2,i]>=x[2,j] or x[6,i]>=x[6,j]:continue
            z[0,4]+=1
            z[0,5]+=w
            persistent=x[3,i]<x[3,j] and x[4,i]<x[4,j] and x[5,i]<x[5,j]
            if persistent:
                z[0,6]+=1
                z[0,7]+=w
            mask=(1 if x[3,i]<x[3,j] else 0)+(2 if x[4,i]<x[4,j] else 0)+(4 if x[5,i]<x[5,j] else 0)+(8 if x[0,i]<x[0,j] else 0)
            z[33+mask//4,2*(mask%4)]+=1
            z[33+mask//4,2*(mask%4)+1]+=w
            for m in range(16):
                d=float(raw[m,i])-float(raw[m,j]);t=x[m,i]==x[m,j];ok=x[m,i]>x[m,j]
                for a in range(1+int(persistent)):
                    row=1+m+16*a
                    z[row,0]+=ok
                    z[row,1]+=ok*w
                    z[row,2]+=t
                    z[row,3]+=t*w
                    z[row,4]+=d
                    z[row,5]+=w*d
                    z[row,6]+=r[m,i]<r[m,j]
                    z[row,7]+=(r[m,i]<r[m,j])*w
    return y

def measure(raw,rel):
    import torch
    u=torch.from_numpy(raw)
    pred=((u+1.)*.5).clamp(torch.finfo(u.dtype).eps,1.)
    order=pred.topk(len(rel),sorted=True).indices.numpy()
    ranks=order.argsort(axis=1)+1
    return trace(raw,rel,pred.numpy(),ranks,order[1])
