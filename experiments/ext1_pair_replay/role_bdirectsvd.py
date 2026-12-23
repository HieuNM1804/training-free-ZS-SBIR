"""Replace only the image projection by its polar factor."""
from .role_bleader import t,np,io,nt,wb,normalize,os,metric,pv,source

def read(x,T,m,j,side):
    if m and side:return x[1 if j==1 else 0]
    if m and j<2:return pv.query(m,x[j],601,30.)
    out=[]
    for u,v in zip(x[0].split(512),x[1].split(512)):
        def logit(z):return source(m,z) if m else 100*(z@T.T)
        if j==2:
            a=logit(u);b=logit(v);l=t.empty_like(a).scatter_(1,a.argsort(1),b.sort(1).values)
        else:l=logit(u if j==0 else v)
        p=l.softmax(1);out.append(normalize(p@m.output_atoms,dim=1).float() if m else p)
    return t.cat(out)

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();lab=t.from_numpy(r['g']);y=lab[r['s']];D={}
    U,s,Vh=t.linalg.svd(v.proj.double(),full_matrices=False);H=(Vh.T/s)@Vh
    D['sv']=s.cpu().numpy();D['err']=float((v.proj.double()@H-U@Vh).abs().max())
    def pair(key):
        z=c[key].cuda();file=io.META/('trace601_'+key+'.pt');D['file'+key]=io.sha(file)
        cls=t.load(file,map_location='cpu',mmap=True,weights_only=True)[:,-1].contiguous().cuda()
        post=t.cat([v.ln_post(b) for b in cls.split(64)])
        assert t.equal(t.cat([normalize(b@v.proj,dim=1) for b in post.split(64)]),z)
        direct=normalize(post.double()@(U@Vh),dim=1).float();back=normalize(z.double()@H,dim=1).float()
        D['diff'+key]=(direct.double()-back.double()).norm(dim=1).cpu().numpy()
        return z,direct
    q,g=pair('q'),pair('g');A,B=c['W' if k=='B' else 'N'].cuda()
    for h in ('BW' if k=='B' else 'N'):
        m=pv.rebuild(*c['W']) if h=='B' else None
        for u,w in [(1,1)]:
            Q=read(q,A,m,u,0);G=read(g,B,m,w,1);rows=[]
            for i in range(0,len(y),64):
                sl=slice(i,i+64);score=(Q[sl]@G.T).cpu()
                rows.append(metric.evaluate.batched_metrics(score,y[sl],lab,0,100))
            key=h+str(u)+str(w);D[key]=t.cat(rows).numpy();print(key,D[key].astype(float).mean(0),flush=True);del Q,G
    np.savez_compressed(io.OUT/('role_'+k.lower()+'directsvd.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')
