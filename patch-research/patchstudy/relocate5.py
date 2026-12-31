from without_fp31 import *
from relocate5_model import build

@t.inference_mode()
def main():
    m=build(Readouts,load());log('start',t.cuda.get_device_name());mode=sys.argv[1]
    for j in '12':
        _,g,l,q,y=paths('sketchy_'+j);file=Path('photo'+j+'.npy')
        assert hashlib.sha256(file.read_bytes()).hexdigest() in Path('gallery_fp.log').read_text()
        G=t.from_numpy(np.load(file)).cuda();assert G.shape==(512,len(g))
        ids=np.sort(np.random.default_rng(42).choice(len(q),1536,replace=False))
        if mode=='rest':ids=np.setdiff1d(np.arange(len(q)),ids)
        else:assert mode=='pilot'
        k=len(g) if j=='1' else 200;L=l.cuda();Y=y[ids].cuda();rank=t.arange(1,k+1,device='cuda')
        h=hashlib.sha256();n=0;rows=[];aux=[];kd=[]
        for vec,info in query_stream(m,[q[i] for i in ids],h):
            end=n+len(vec);raw=vec@G
            s=((1+raw)*.5).clamp(t.finfo(t.float32).eps,1.)
            ix=s.argsort(dim=2,descending=True,stable=True)[:,:,:k]
            hit=L[ix].eq(Y[n:end,None,None]).float();cnt=hit.cumsum(2)
            ap=(hit*cnt/rank).sum(2)*100/cnt[:,:,-1].clamp_min(1)
            if n%1024==0:
                label=y[ids[n]].repeat(36);pairs=zip(raw[0].cpu(),label)
                check=t.cat(list(metrics.metric_batches(pairs,l,0 if j=='1' else k,100 if j=='1' else 200,1)))[:,0]*100
                kd.append((check-ap[0].cpu()).abs().max().item());log('progress',j,end,kd[-1])
            rows.append(ap.cpu());aux.append(info.cpu());n=end
        a=t.cat(rows).numpy();x=t.cat(aux).numpy()
        assert a.shape==(len(ids),36) and np.isfinite(a).all() and np.isfinite(x).all()
        if mode=='pilot':assert abs(a[:,0].mean(dtype=float)-[69.026,67.154][int(j)-1])<.001
        f=Path('relocate5_'+mode+'_'+j+'.npz')
        np.savez_compressed(f,ap=a,x=x,y=y[ids].numpy(),ids=ids,kd=kd,rgb=h.hexdigest())
        log('saved',j,hashlib.sha256(f.read_bytes()).hexdigest(),a[:,0].mean(dtype=float),max(kd))
    log('DONE',mode)
if __name__=='__main__':main()
