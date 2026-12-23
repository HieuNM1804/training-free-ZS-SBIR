from .role_brenew import io,nt,t,np,wb,normalize,metric,os
from .role_b1inverse import pv

def sample(r,s,pos,gen):
    h=pos.gather(1,r);k=(~h).cumsum(1);w=h.double()*k/t.arange(1,r.size(1)+1,device=r.device)
    loss=w.sum(1)/h.sum(1)
    w[loss==0,0]=1
    j=t.multinomial(w,512,replacement=True,generator=gen)
    u=t.rand(j.shape,generator=gen,device=r.device,dtype=t.double)
    i=(u*k.gather(1,j)).long()
    neg=t.searchsorted(k,i,right=True)
    pp=r.gather(1,j);nn=r.gather(1,neg)
    ok=s.gather(1,pp)<s.gather(1,nn)
    assert ((j>neg)|(loss[:,None]==0)).all()
    return pp,nn,ok,loss

def compare(z,pp,nn):
    p=z.gather(1,pp);n=z.gather(1,nn)
    return (p>n).float()+.5*(p==n)

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();t.set_num_threads(2)
    lab=t.from_numpy(r['g']);y=lab[t.from_numpy(r['s']).long()];gen=t.Generator(device='cuda').manual_seed(42)
    q,g=c['q'].cuda(),c['g'].cuda();model=pv.rebuild(*c['W']);D,T=c['N'].cuda();U,V=c['W'].cuda()
    def query(x):return pv.query(model,x,601,30.)
    def z(x,W):return (100*(x@W.T)).softmax(1)
    Q=query(q);P=z(q,D);H=z(g,T);C=z(q,U);F=z(g,V)
    def states(tag):
        h=t.load(io.META/('trace601_'+tag+'.pt'),weights_only=True,mmap=True)
        for l in range(20,24):yield t.cat([normalize(v.ln_post(a[:,l].cuda().contiguous())@v.proj,dim=-1) for a in h.split(64)])
    sampled=[]
    cnt=[];aps=[]
    for i,h in enumerate(Q.split(64)):
        sl=slice(64*i,64*i+len(h));ranks=[];m=[]
        for score in (h@g.T,P[sl]@H.T):
            s=score.cpu();m.append(metric.evaluate.batched_metrics(s,y[sl],lab,0,100))
            ranks.append(((s+1.)*.5).clamp(min=t.finfo(s.dtype).eps,max=1.).topk(len(lab),dim=1,sorted=True).indices.cuda())
        pos=(y[sl,None]==lab).cuda();pairs=[]
        for a in (0,1):
            pp,nn,ok,loss=sample(ranks[a],ranks[1-a].argsort(1),pos,gen)
            assert t.max(abs(1-loss.cpu()-m[a][:,0]))<1e-6
            pairs.append((pp,nn,ok))
        left,right=(h,g) if k=='B' else (P[sl],H)
        def test(s):
            out=[]
            for pp,nn,ok in pairs:
                win=compare(s,pp,nn)
                out.extend([(win*mask).view(len(h),2,-1).sum(2) for mask in [ok,~ok]])
            return t.stack(out,2)
        rows=[test(t.ones_like(score)),test(C[sl]@F.T),test(left@right.T)]
        sampled.append(pairs)
        cnt.append((2*t.stack(rows,-1)).short().cpu());aps.append(t.cat(m,1))
        if i%50==0:print(k,i,flush=True)
    cs=[t.cat(cnt)];meta=[]
    for level,(x,b) in enumerate(zip(states('q'),states('g')),20):
        print(k,'stage',level,flush=True)
        x=query(x) if k=='B' else z(x,D)
        b=b if k=='B' else z(b,T)
        cnt=[]
        for i,h in enumerate(Q.split(64)):
            pairs=sampled[i];sl=slice(64*i,64*i+len(h))
            left,right=(h,g) if k=='B' else (P[sl],H)
            cnt.append((2*t.stack([test(left@b.T),test(x[sl]@right.T)],-1)).short().cpu())
        cs.append(t.cat(cnt));del x,b
    name='role_'+k.lower()+'twopath'
    np.savez_compressed(io.OUT/(name+'.npz'),a=t.cat(cs,-1).numpy(),m=t.cat(aps).numpy(),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run('B')
