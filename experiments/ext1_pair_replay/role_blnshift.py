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
    if k=='B':score('once',Q,G)
    else:score('twice',*normalize(t.cat((Q,G)),dim=1).split([len(y),len(lab)]))
    def swap(x,y,T,m):
        out=[]
        for a,b in zip(x.split(512),y.split(512)):
            def logits(u):return source(m,u) if m else 100*(u@T.T)
            u,w=logits(a),logits(b)
            P=t.empty_like(u).scatter_(1,u.argsort(1),w.sort(1).values).softmax(1)
            out.append(normalize(P@m.output_atoms,dim=1).float() if m else P)
        return t.cat(out)
    for tag in ('BW' if k=='B' else 'N'):
        m=pv.rebuild(*c['W']) if tag=='B' else None
        if m:
            score('Bquery',pv.query(m,q,601,30.),G)
            score('Bgallery',pv.query(m,Q,601,30.),g)
        score(tag+'scale',swap(Q,q,A,m),G if m else swap(G,g,B,m))
        score(tag+'rank',swap(q,Q,A,m),G if m else swap(g,G,B,m))
    np.savez_compressed(io.OUT/('role_'+k.lower()+'lnshift.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')
