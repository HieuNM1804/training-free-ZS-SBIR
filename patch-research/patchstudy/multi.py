from without_fp31 import *

@t.inference_mode()
def evaluate_model(cls,tag,limit=1536):
    m=cls(load());log('start',tag,t.cuda.get_device_name(),m.names)
    for j in '12':
        split='sketchy_'+j;_,g,gl,q,y=paths(split);ref=np.load('../ab_'+j+'.npz')
        assert np.array_equal(y.numpy(),ref['labels'])
        ids=np.sort(np.random.default_rng(42).choice(len(q),limit,replace=False)) if limit else np.arange(len(q))
        file=Path('depth'+j+'.npy');assert hashlib.sha256(file.read_bytes()).hexdigest() in Path('depth.log').read_text()
        G=t.from_numpy(np.load(file)).cuda();assert G.shape==(6,512,len(g))
        h=hashlib.sha256();rows=[];extras=[];n=0;Y=y[ids].cuda();L=gl.cuda();cut=len(g) if j=='1' else 200
        rank=t.arange(1,cut+1,device='cuda');pr=100 if j=='1' else 200
        for vec,info in query_stream(m,[q[i] for i in ids],h):
            scores=((m.compare(vec,G)+1)*.5).clamp(min=t.finfo(t.float32).eps,max=1.)
            ix=scores.argsort(dim=-1,descending=True,stable=True)[:,:,:cut]
            hit=L[ix].eq(Y[n:n+len(info),None,None]).float();cum=hit.cumsum(2)
            ap=(hit*cum/rank).sum(2)*100/cum[:,:,-1].clamp_min(1)
            rows.append(t.stack([ap,cum[:,:,pr-1]*(100/pr),t.cat([vec[:,:2],vec[:,2:].repeat(1,6,1)],1).norm(dim=2)],-1).cpu());extras.append(info.cpu());n+=len(info)
            if n==32 or n%2048==0:log(j,n,'queries')
        v=t.cat(rows).numpy();extra=t.cat(extras).numpy();err=abs(v[:,:2,0]-ref['kd'][ids][:,[1,5]]).mean(0)
        assert n==len(ids) and np.isfinite(v).all() and np.isfinite(extra).all() and err.max()<.01 and abs(v[:,:,2]-1).max()<.001,err
        if not limit:assert h.hexdigest()==str(ref['rgb'])
        assert v.shape[1]==len(m.names)
        dest=Path(tag+'_'+j+'.npz');np.savez_compressed(dest,ap=v[:,:,0],pr=v[:,:,1],extra=extra,y=y[ids].numpy(),names=m.names,err=err,rgb=h.hexdigest(),ids=ids)
        log('saved',dest,hashlib.sha256(dest.read_bytes()).hexdigest(),v[:,:,0].mean(0,dtype=float).round(3),err)
    log('DONE',tag)

