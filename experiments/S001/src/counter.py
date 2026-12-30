"""Counterfactual scores independent of all class and path information."""
import numpy as np
from masks import render
from gallery import device
from common import t
from concurrent.futures import ThreadPoolExecutor
from collections import deque
NAMES=['FP','coherent8','random8','local8','random16','mean16','cf','swap','local_cf','random_cf']

def scores(v,pixels,bank):
    # Inner product is linear. Together these ten rows require 33 distinct encodings.
    a=t.as_tensor(pixels.reshape(-1,224,224,3))
    q=t.cat([device(v,x) for x in a.split(96)]).reshape(len(pixels),33,512)
    b=q[:,0];c=q[:,1:9];r=q[:,9:17];z=q[:,17:25];l=q[:,25:]
    cm,rm,zm,lm=[x.mean(1) for x in [c,r,z,l]]
    # Normalize the sum of a fixed-weight FP query and its mean paired difference.
    # Swapped roles use an image-independent, balanced, prespecified sign pattern.
    sign=q.new_tensor([1,-1,1,-1,-1,1,-1,1])[None,:,None]
    def norm(x):return t.nn.functional.normalize(x,dim=-1)
    variants=[b,(b+8*cm)/9,(b+8*rm)/9,(b+8*lm)/9,(b+8*(rm+zm))/17,
              (b+8*(cm+rm))/17,norm(b+rm-cm),norm(b+((r-c)*sign).mean(1)),
              norm(b+rm-lm),norm(b+rm-zm)]
    out=t.stack(variants,dim=1)@bank.T
    assert t.isfinite(out).all()
    return out.cpu()

def batches(images,workers=6,n=4):
    def one(i):return render(images[i].numpy())
    with ThreadPoolExecutor(workers) as pool:
        pending=deque()
        for i in range(0,len(images),n):
            pending.append([pool.submit(one,j) for j in range(i,min(len(images),i+n))])
            if len(pending)>=3:
                yield tuple(map(np.stack,zip(*(f.result() for f in pending.popleft()))))
        while pending:yield tuple(map(np.stack,zip(*(f.result() for f in pending.popleft()))))
