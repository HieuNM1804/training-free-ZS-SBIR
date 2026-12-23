import torch as t,numpy as np,sys
from . import vote
from .pooling import prepare,neighbors
from experiments.ext1_pair_replay.radial import io
from experiments.ext1_pair_replay.role_energyclamp import assess
@t.inference_mode()
def run():
    t.set_num_threads(2);io.setup();t.manual_seed(42)
    cache=io.META/'native18.pt';a=t.load(cache,map_location='cpu',mmap=True,weights_only=True)
    q,g,T=[a[k].cuda() for k in ('q','g','N')];Q,G=prepare(q,g,T,'Z')
    z=t.cat([b@G.T for b in Q.split(64)])
    ids=z.topk(256,1).indices;M=t.zeros_like(z).scatter_(1,ids,1.)
    del Q
    outputs=[];audit=[];errors=[];dev=int(sys.argv[1]);_,l,s=io.labels();y=l[s]
    idx=neighbors(g,256);tags=['reverse','uniform'] if dev==0 else ['perm','same']
    for tag in tags:
        print(tag,flush=True)
        if tag=='same':idx=neighbors(t.nn.functional.normalize(G,dim=1),256)
        W=vote.matrix(idx)
        if tag=='uniform':W=(W>0).float()
        if tag=='perm':W=W[:,t.randperm(len(g),generator=t.Generator().manual_seed(42))]
        data=t.cat([((z[i:i+64]+(.5/256)*(M[i:i+64]@W.T))/1.50001).cpu() for i in range(0,len(z),64)])
        del W
        ap,err=assess((i,data[i:i+64]) for i in range(0,len(z),64));outputs.append(ap);errors.append(err)
        if tag=='reverse':
            for i in range(0,len(z),64):
                sl=slice(i,i+64);b=data[sl];top=((b+1)*.5).topk(len(g),1).indices[:,:200]
                old=((z[sl].cpu()+1)*.5).topk(len(g),1).indices[:,:200]
                hit=l[top]==y[sl,None];prev=l[old]==y[sl,None]
                head=(hit.cumsum(1)*hit/t.arange(1,201)).sum(1)/(l[None,:]==y[sl,None]).sum(1)
                before=t.zeros_like(b,dtype=t.bool).scatter_(1,old,prev);after=t.zeros_like(before).scatter_(1,top,hit)
                audit.append(t.stack([head,(after&~before).sum(1),(before&~after).sum(1)],1).numpy())
        del data
    np.savez_compressed(io.OUT/f'goal23_shared{dev}.npz',mode=tags,result=outputs,err=errors,stats=np.concatenate(audit) if audit else [],cache=io.sha(cache),code=io.sha(__file__),seed=42,gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
