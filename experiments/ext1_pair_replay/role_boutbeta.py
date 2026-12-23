from .role_bpolar import source
"""Decompose the last visual LN before and after P and through native text heads."""
from .role_bpolar import t,np,io,nt,wb,normalize,os,metric,pv,read

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();lab=t.from_numpy(r['g']);y=lab[r['s']];D={}
    ln=v.ln_post;A,B=c['W' if k=='B' else 'N'].cuda();src=t.as_tensor(r['s'],dtype=t.long)
    def get(key):
        f=io.META/f'trace601_{key}.pt';D['file'+key]=io.sha(f)
        return t.load(f,weights_only=True,mmap=True,map_location='cpu')[:,-1].contiguous().cuda()
    h=t.cat([get(j) for j in 'qg']);z=t.nn.functional.layer_norm(h,(768,),eps=ln.eps)
    D['err']=float((ln(h)-(z*ln.weight+ln.bias)).abs().max())
    path=io.OUT/('role_'+k.lower()+'offset.npz');D['offset']=io.sha(path);o=np.load(path)
    def score(u,Q,G):
        t0=o[u[0]+'q'][:,1];t1=o[u[0]+'g'][:,:2];out=[]
        for i in range(0,len(y),64):
            sl=slice(i,i+64);s=(Q[sl]@G.T).cpu();hit=y[sl,None]==lab
            rank=((s+1)*.5).clamp(min=t.finfo(s.dtype).eps,max=1.).topk(len(lab),1).indices
            z=hit.gather(1,rank).cuda();m=t.from_numpy((t0[sl,None]!=t1[:,0])&(t0[sl,None]!=t1[:,1])).gather(1,rank).cuda()
            r=t.arange(1,len(lab)+1,device=z.device,dtype=t.double);P=z.sum(1);a=z&m
            ap=(z.cumsum(1)*z/r).sum(1)/P
            outside=((m&~z).cumsum(1)*a/r).sum(1)/P
            sub=(a.cumsum(1)*a/m.cumsum(1).double().clamp_min(1)).sum(1)/a.sum(1).clamp_min(1)
            out.append(t.stack((ap,outside,sub,a.sum(1),m.sum(1)),1).cpu())
        D[u]=t.cat(out).numpy();print(u,D[u].mean(0),flush=True)
    def project(f):
        return tuple(t.cat([normalize(b@v.proj,dim=1) for b in arr.split(64)])
                     for arr in f.split([len(y),len(lab)]))
    post=t.cat([ln(b) for arr in h.split([len(y),len(lab)]) for b in arr.split(64)])
    for key,arr in zip('qg',project(post)):
        assert t.equal(arr,c[key].cuda()),key
    print('exact native both',D['err'],flush=True)
    Q,G=project(post);q,g=project(z*ln.weight)
    for tag in ('BW' if k=='B' else 'N'):
        m=pv.rebuild(*c['W']) if tag=='B' else None
        for i,j in [(1,1),(1,0)]:
            score(tag+str(i)+str(j),read((q,Q),A,m,i,0),read((g,G),B,m,j,1))
    np.savez_compressed(io.OUT/('role_'+k.lower()+'outbeta.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')
