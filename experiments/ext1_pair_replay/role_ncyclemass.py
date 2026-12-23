from pathlib import Path
import os
from .role_b1inverse import io,t,np,nt

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(2);r,c=nt.cached();tag=Path(__file__).stem
    k='W' if tag=='role_bcyclemass' else 'N';file=io.OUT/(tag[:-4]+'word.npz')
    w=t.from_numpy(np.load(file)['w']).cuda();T=c[k].cuda()
    Q,G=[t.cat([(100*(b.cuda()@h.T)).softmax(1) for b in c[a].split(512)]) for a,h in zip('qg',T)]
    G=G.double();z=G@w;g=t.from_numpy(r['g']).cuda();y=g[r['s']];allx=[]
    assert z.min()>0 and len(y)==14179 and len(g)==17100
    rank=t.arange(1,len(g)+1,device='cuda',dtype=t.double)
    for i in range(0,len(Q),128):
        q=Q[i:i+128].double();a=q@G.T
        m=((q*w.square())@G.T)/(q@w)[:,None]
        part=[]
        for score in (a,m,a/z,m/z):
            idx=score.argsort(dim=1,descending=True,stable=True)
            hit=(g[idx]==y[i:i+len(q),None]).double()
            part.append(((hit.cumsum(1)/rank)*hit).sum(1)/hit.sum(1))
        allx.append(t.stack(part,1).cpu())
        if i%4096==0:print(k,i,flush=True)
    x=t.cat(allx).numpy();print(k,x.mean(0),flush=True)
    np.savez_compressed(io.OUT/(tag+'.npz'),ap=x,z=z.cpu().numpy(),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),word=io.sha(file),dev=os.environ['CUDA_VISIBLE_DEVICES'],ck=io.visual.CHECKPOINT_SHA)
if __name__=='__main__':run()
