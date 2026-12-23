"""Decompose the last visual LN before and after P and through native text heads."""
from .role_bpolar import source,t,np,io,nt,wb,normalize,os,metric,pv,read

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();lab=t.from_numpy(r['g']);y=lab[r['s']];D={}
    ln=v.ln_post;A,B=c['W' if k=='B' else 'N'].cuda();src=t.as_tensor(r['s'],dtype=t.long)
    def get(key):
        f=io.META/f'trace601_{key}.pt';D['file'+key]=io.sha(f)
        return t.load(f,weights_only=True,mmap=True,map_location='cpu')[:,-1].contiguous().cuda()
    h=t.cat([get(j) for j in 'qg']);z=t.nn.functional.layer_norm(h,(768,),eps=ln.eps)
    D['err']=float((ln(h)-(z*ln.weight+ln.bias)).abs().max())
    def score(tag,Q,G):
        A=t.empty((len(y),4 if k=='N' else 2),dtype=t.double)
        def win(x,mask):return ((x.sign()+1)*mask).sum(1)/mask.sum(1)/2
        for label in y.unique():
            idx=t.where(y==label)[0];ids=src[idx];mask=ids[:,None]!=ids
            V=(Q[idx]@G[ids].T).cpu().double();assert mask.any(1).all()
            if k=='N':assert V.min()>0
            for j,M in enumerate([V,V.log()] if k=='N' else [V]):
                x=M.diag()[:,None]-M;A[idx,2*j]=win(x,mask);A[idx,2*j+1]=win(x+x.T,mask)
        D[tag]=A.numpy();print(tag,A.mean(0),flush=True)
    def project(f):
        return tuple(t.cat([normalize(b@v.proj,dim=1) for b in arr.split(64)])
                     for arr in f.split([len(y),len(lab)]))
    post=t.cat([ln(b) for arr in h.split([len(y),len(lab)]) for b in arr.split(64)])
    for key,arr in zip('qg',project(post)):
        assert t.equal(arr,c[key].cuda()),key
    print('exact native both',D['err'],flush=True)
    Q,G=project(post);q,g=project(z+ln.bias)
    m=pv.rebuild(*c['W']) if k=='B' else None
    def native(x,y):return read((x,x),A,m,0,0),read((y,y),B,m,0,1)
    a,b=native(Q,G);u,w=native(q,g)
    score('base',a,b);score('full',u,w);score('q',u,b);score('g',a,w)
    np.savez_compressed(io.OUT/('role_'+k.lower()+'gpair.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')
