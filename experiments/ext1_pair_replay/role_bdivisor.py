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
    def score(u,Q,G):
        out=[]
        for i in range(0,len(y),64):
            sl=slice(i,i+64);s=(Q[sl]@G.T).cpu();hit=y[sl,None]==lab
            a=metric.evaluate.batched_metrics(s,y[sl],lab,0,100);w=s.gather(1,src[sl,None])
            auc=(((s<w)*hit).sum(1)+.5*(((s==w)*hit).sum(1)-1))/(hit.sum(1)-1)
            out.append(t.cat((a,auc[:,None]),1))
        D[u]=t.cat(out).numpy();print(u,D[u].astype(float).mean(0),flush=True)
    def project(f):
        return tuple(t.cat([normalize(b@v.proj,dim=1) for b in arr.split(64)])
                     for arr in f.split([len(y),len(lab)]))
    post=t.cat([ln(b) for arr in h.split([len(y),len(lab)]) for b in arr.split(64)])
    for key,arr in zip('qg',project(post)):
        assert t.equal(arr,c[key].cuda()),key
    print('exact native both',D['err'],flush=True)
    Q,G=project(post);q,g=project(z*ln.weight)
    def raw(f):
        return t.cat([b@v.proj for b in f[len(y):].split(64)])
    X=[raw(z*ln.weight),raw(post)];n=[t.cat([b.norm(p=2.,dim=1,keepdim=True).clamp_min(1e-12) for b in a.split(64)]) for a in X]
    def divide(x,d):return t.cat([b/w.expand_as(b) for b,w in zip(x.split(64),d.split(64))])
    print('errors',float((divide(X[0],n[0])-g).abs().max()),float((divide(X[1],n[1])-G).abs().max()),flush=True)
    assert t.equal(divide(X[0],n[0]),g) and t.equal(divide(X[1],n[1]),G)
    D['errb']=float((X[1]-X[0]-ln.bias@v.proj).abs().max())
    def prob(b):return (100*(b@B.T)).double()
    def partition(g):
        out=[]
        for b in g.split(512):
            a=prob(b);out.append(a.logsumexp(1)-a.mean(1))
        return t.cat(out)
    Z=[partition(b) for b in [g,G]]
    for tag in ('BW' if k=='B' else 'N'):
        m=pv.rebuild(*c['W']) if tag=='B' else None
        query=read((Q,Q),A,m,0,0)
        for i,j in [(0,0),(1,1),(1,0),(0,1)]:
            gg=divide(X[i],n[j])
            if m:score(tag+str(i)+str(j),query,gg)
            else:
                gallery=read((gg,gg),B,m,0,1)
                score(tag+str(i)+str(j),query,gallery);del gallery
        del query
        if m:continue
        for j,gg in enumerate((g,G)):
            gallery=t.empty(len(gg),len(B),dtype=t.double,device='cuda')
            for out,b in zip(gallery.split(512),gg.split(512)):out.copy_(prob(b).softmax(1))
            rows=[]
            for i in range(0,len(y),64):
                sl=slice(i,i+64);query=(100*(Q[sl]@A.T)).double().softmax(1)
                l=(query@gallery.T).log();assert t.isfinite(l).all()
                hit=(y[sl,None]==lab).cuda();rank=t.arange(1,len(lab)+1,device=l.device,dtype=t.double)
                def ap(x):
                    z=hit.gather(1,x.argsort(dim=1,descending=True))
                    return (z*z.cumsum(1)/rank).sum(1)/z.sum(1)
                rows.append(t.stack([ap(l+Z[j]-u) for u in Z],1).cpu())
            del gallery
            D[tag+'L'+str(j)]=t.cat(rows).numpy();print(tag,j,D[tag+'L'+str(j)].mean(0),flush=True)
    np.savez_compressed(io.OUT/('role_'+k.lower()+'divisor.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')
