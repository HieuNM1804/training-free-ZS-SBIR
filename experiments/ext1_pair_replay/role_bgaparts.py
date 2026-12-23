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
        linked=src.bincount(minlength=len(lab))>0
        out=[]
        for i in range(0,len(src),64):
            sl=slice(i,i+64);s=(Q[sl]@G.T).cpu();hit=y[sl,None]==lab
            rank=((s+1)*.5).clamp(min=t.finfo(s.dtype).eps,max=1.).topk(len(lab),1).indices
            z=hit.gather(1,rank).cuda();mask=linked[rank].cuda()
            pos=t.arange(1,len(lab)+1,device=z.device,dtype=t.double)
            prec=z.cumsum(1)/pos
            A=z&mask;B=z&~mask
            out.append(t.stack([A.sum(1),B.sum(1),(A*prec).sum(1),(B*prec).sum(1)],1).cpu())
        D[tag]=t.cat(out).numpy();print(tag,D[tag].mean(0),flush=True)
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
    score('base',a,b);score('full',u,w)
    np.savez_compressed(io.OUT/('role_'+k.lower()+'gaparts.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')
