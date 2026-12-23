import os
from .role_b1inverse import io,t,np,nt
from . import role_writebind as wb

@t.inference_mode()
def run(k):
    reader=wb.setup();ref,c=nt.cached();v=reader.visual
    path=io.META/'trace601_q.pt';old=np.load(io.OUT/'role_b1trace.npz');assert old['states']==io.sha(path)
    X=t.load(path,mmap=True,weights_only=True)[:,16:25].cuda().double();ln=v.ln_post
    H=t.cat([X[:,:1],X[:,1:]-X[:,:-1]],1)
    H=(H-H.mean(-1,True))*ln.weight.double()/(X[:,-1].var(1,unbiased=False,keepdim=True)[:,None]+ln.eps).sqrt()
    H[:,0]+=ln.bias.double();H=H@v.proj.double();del X
    H/=H.sum(1).norm(dim=1)[:,None,None];x=c['q'].cuda().double()
    err=(H.sum(1)-x).abs().max();print('CLS',err);assert err<1e-5
    src=t.from_numpy(ref['s']).long().cuda();g=t.from_numpy(ref['g']).long().cuda();y=g[src]
    path2=io.META/'idloss22.pt'
    if k=='B':
        L=t.load(path2,weights_only=True,mmap=True)[k].cuda()
    else:
        q,G=[t.cat([(100*(b.cuda()@T.T)).softmax(1) for b in c[u].split(512)]) for u,T in zip('qg',c[k].cuda())]
        L=[];a=t.arange(1,len(g)+1,device='cuda').double()
        for i in range(0,len(y),64):
            o=(((q[i:i+64]@G.T).cpu()+1)*.5).topk(len(g),1).indices.cuda();hit=g[o]==y[i:i+64,None]
            w=hit/(hit.sum(1,True)*a);neg=(~hit)*w.flip(1).cumsum(1).flip(1)
            z=(neg/neg.sum(1,True)).sqrt().float();L.append(t.empty_like(z).scatter_(1,o,z))
        L=t.cat(L);del q,G
    F=c['g'].cuda().double();M=t.stack([F[g==i].mean(0) for i in range(25)])
    ff=t.cat([(z.double().square()*(g!=y[i*128:i*128+128,None]))@t.cat([F,M[g]],1) for i,z in enumerate(L.split(128))])
    del L
    data=np.load(io.OUT/'role_nidloss.npz');a,b=[t.from_numpy(data[h]).cuda() for h in ('a','b')]
    terms=[];check=[]
    for u,w in zip(a.split(256),b.split(256)):
        def proj(Z):
            miss,cl=ff.split(512,1);z=Z[u]-Z[w]
            return t.stack([.5*(z*(X[u]-X[w])[:,None]).sum(-1) for X in (miss,cl)]+[.5*((Z[u]+Z[w])*X[:,None]).sum(-1) for X in ((M[y[u]]-M.mean(0))*25/24,F[src[u]]-M[y[u]])],1)
        terms.append(proj(H));check.append(proj(x[:,None]))
    X=t.cat(terms);err2=(X.sum(-1)-t.cat(check).squeeze(-1)).abs().max();assert err2<1e-5
    print(k,X.mean(0),err2,flush=True)
    np.savez_compressed(io.OUT/('role_'+k.lower()+'idpath.npz'),x=X.float().cpu().numpy(),err=err.item(),err2=err2.item(),ref=io.sha(io.OUT/'role_nidloss.npz'),code=io.sha(__file__),ck=io.visual.CHECKPOINT_SHA,states=old['states'],dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run('B')
