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
    Q,G=project(post);q,g=project(z+ln.bias)
    m=pv.rebuild(*c['W']) if k=='B' else None
    def match(x,target,T,tag):
        out=[];track=[]
        def logits(u):return source(m,u) if m else 100*(u@T.T)
        def entropy(p):return -t.special.xlogy(p,p).sum(1,True)
        for a,b in zip(x.split(512),target.split(512)):
            L=logits(a);goal=entropy(logits(b).softmax(1));orig=entropy(L.softmax(1))
            lo=t.zeros_like(goal);hi=lo+1
            for _ in range(12):
                above=entropy((hi*L).softmax(1))>goal
                if not above.any():break
                hi=t.where(above,hi*2,hi)
            for _ in range(26):
                mid=(lo+hi)*.5;above=entropy((mid*L).softmax(1))>goal
                lo=t.where(above,mid,lo);hi=t.where(above,hi,mid)
            P=(mid*L).softmax(1)
            track.append(t.cat((orig,goal,entropy(P),mid),1))
            out.append(normalize(P@m.output_atoms,dim=1).float() if m else P)
        D['track'+tag]=t.cat(track).cpu().numpy();v0,v1,v2,temp=D['track'+tag].T
        print(tag,'entropy',v0.mean(),v1.mean(),abs(v2-v1).max(),temp.mean(),flush=True)
        assert abs(v2-v1).max()<1e-4
        return t.cat(out)
    def native(x,y):return read((x,x),A,m,0,0),read((y,y),B,m,0,1)
    a,b=native(Q,G);u,w=native(q,g)
    score('base',a,b);score('full',u,w);score('q',u,b);score('g',a,w)
    del a,u,b,w
    for name,x,h,gimg,j in [('concentration',Q,q,G,g),('direction',q,Q,g,G)]:
        score(name,match(x,h,A,name+'q'),G if m else match(gimg,j,B,name+'g'))
    np.savez_compressed(io.OUT/('role_'+k.lower()+'gentropy.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')
