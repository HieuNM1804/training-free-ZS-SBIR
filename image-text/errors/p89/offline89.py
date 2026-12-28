import sys,runpy,ctypes as c,os
lib=c.CDLL('libseccomp.so.2');lib.seccomp_init.restype=c.c_void_p
ctx=c.c_void_p(lib.seccomp_init(0x7fff0000))
assert ctx
for n in [b'connect',b'sendto',b'sendmsg',b'sendmmsg']:
 assert lib.seccomp_rule_add(ctx,0x5000d,lib.seccomp_syscall_resolve_name(n),0)==0
assert lib.seccomp_load(ctx)==0
print('offline',os.getpid(),flush=True)
"""P89 evaluator only: expected overlap, conditional on the true photo and query."""
import numpy as np

def baseline(pred,rank,gallery,label):
    good=gallery==label
    pos=pred[:2,good];r=rank[good];R=len(r)
    weights=1./(R*r.astype(float));bands=np.searchsorted([200,1000],r)
    a=np.zeros((2,R));b=np.zeros((4,R));n=0
    for c in np.unique(gallery):
        if c==label:continue
        neg=np.sort(pred[:2,gallery==c],axis=1);N=neg.shape[1];n+=N
        C,Z=[N-np.searchsorted(x,y,side='right') for x,y in zip(neg,pos)]
        a[0]+=C;a[1]+=Z
        b[0]+=C*Z/N
        b[1]+=np.maximum(0,C+Z-N)
        b[2]+=np.minimum(C,Z)
    b[3]=a[0]*a[1]/n
    return np.stack([np.bincount(bands,weights=weights*x,minlength=3) for x in b],1)

from pathlib import Path
from experiments.one_sketch import evaluate as e
measure=e.measure
rows=[]
def extra(scores,label,gallery,counter):
    result=measure(scores,label,gallery,counter)
    kd=((scores[:2]+1.)*.5).clamp(e.torch.finfo(scores.dtype).eps,1.)
    rank=e.ranked(scores[1],len(gallery)).numpy().argsort()+1
    table=baseline(kd.numpy(),rank,gallery.numpy(),label)
    shared=result[-1][1][:,0]
    assert np.all(table[:,1]<=shared+1.e-12) and np.all(shared<=table[:,2]+1.e-12)
    rows.append(table)
    return result
e.measure=extra
out=Path('out89')
assert not out.exists()
out.mkdir()
e.run(out,True)
assert len(rows)==14181
np.testing.assert_array_equal(rows[0],rows[1]);np.testing.assert_array_equal(rows[0],rows[2])
np.save(out/'null89.npy',np.stack(rows[2:]))
print('P89',e.digest((out/'null89.npy').read_bytes()))
