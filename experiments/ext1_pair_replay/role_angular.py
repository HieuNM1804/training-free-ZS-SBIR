"""Ext-1. Isolate final block rotation from logit concentration on the same RGB input."""
from pathlib import Path
from .radial import io,torch,np,normalize,metric
from . import native_ties as nt,refine_measure as rm

def extract(ck,paths,reference):
    reader=io.visual.VisualReadouts(ck);v=reader.visual;last=reader.blocks[-1]
    assert not any(p.requires_grad for p in v.parameters())
    mean,sd=[torch.tensor(t,device='cuda')[:,None,None] for t in (io.CLIP_MEAN,io.CLIP_STD)]
    states=[];mid=[]
    hook=last.ln_2.register_forward_pre_hook(lambda mod,args:mid.append(args[0][0].clone()))
    for b in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        z=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
        for block in reader.blocks[:-1]:z=block(z)
        f=last(z)[0];assert len(mid)==1
        states.append(torch.stack([normalize(v.ln_post(h)@v.proj,dim=1) for h in (z[0],mid.pop(),f)]))
    hook.remove();X=torch.cat(states,1);assert torch.equal(X[-1],reference.cuda())
    print('native RGB exact',X.shape,flush=True);return X

def changes(X,t,mu):
    z=100*(X.double()@t.double().T);mu=mu.double();mu=mu/mu.sum()
    scale=(((z-(z@mu)[...,None]).square()@mu).sqrt())
    mid=z[:-1]*(scale[1:]/scale[:-1])[...,None]
    def post(a):return (a+mu.log()).log_softmax(-1)
    z=post(z);mid=post(mid)
    return torch.stack([mid-z[:-1],z[1:]-mid,z[1:]-z[:-1]],1)

def retrieval(X,T,mu,G):
    scores=[]
    for x in X:
        a=rm.embed(x,T[0],mu,False)
        scores.append(torch.cat([(b@G.T).cpu() for b in a.split(64)]));del a
    return scores

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];X=extract(ck,io.paths()[0],c['q'])
    G=rm.embed(c['g'].cuda(),T[1],mu,False);scores=retrieval(X,T,mu,G);del G
    Q=rm.embed(X[-1],T[0],mu,True);G=rm.embed(c['g'].cuda(),T[1],mu,True)
    # At this point all retrieval scores are immutable. IDs enter below this line only.
    g=torch.as_tensor(r['g'],dtype=torch.long);s=torch.as_tensor(r['s'],dtype=torch.long);y=g[s]
    def evaluate(v):
        return torch.cat([metric.evaluate.batched_metrics(a,b,g,0,100) for a,b in zip(v.split(64),y.split(64))]).double()
    ap=torch.stack([evaluate(a) for a in scores],1);del scores
    import hashlib
    ap_hash=hashlib.sha256(ap[:,-1].numpy().astype('<f8').tobytes()).hexdigest()
    assert ap_hash=='1b08a9d28a4149f55e98fe351f1050e028aae0bccb3bd1cbae5fc7020f3394e4',ap_hash
    val=ap[:,:,0];gap=val[:,:2]-val[:,2:];print('AP',ap.mean(0),flush=True)
    rows=[];errs=[];s=s.cuda();g=g.cuda();y=y.cuda();cnt=s.bincount(minlength=len(g))
    def means(v,idx):return v.new_zeros(len(g),v.size(1)).index_add_(0,idx,v)/cnt.clamp_min(1)[:,None]
    agg=means(Q,s);total=G.double().sum(0)
    for k in range(25):
        mask=(y==k);ids=mask.nonzero().flatten();valid=ids[cnt[s[mask]]>1]
        m=g==k;src=m&(cnt>0);assert src.sum()==100
        cs=agg[src].double().sum(0);gs=G[m].double().sum(0);out=(total-gs)/(~m).sum()
        a=ids.cpu();h=gap[a];v=torch.cat([ap[a].flatten(1),h.clamp_min(0),h.clamp_max(0),(h>0).double()],1).sum(0)
        acc=0
        for i in valid.split(64):
            j=s[i];u=agg[j].double();q=Q[i].double();f=G[j].double()
            targets=torch.stack([u+(u-q)/(cnt[j,None]-1),(cs-u)/99,f,(gs-f)/(m.sum()-1),out.expand_as(u)])
            dx=changes(X[:,i],T[0],mu)
            t=torch.einsum('abnd,cnd->abcn',dx,targets)
            errs.append((t[:,0]+t[:,1]-t[:,2]).abs().max())
            acc=acc+t.sum(3)
        rows.append(torch.cat([v.new_tensor([len(a),len(valid)]),v,acc.flatten().cpu()]))
        if k%5==0:print(k,flush=True)
    A=torch.stack(rows);err=torch.stack(errs).max().item();assert A.isfinite().all() and err<1e-9
    np.savez_compressed(io.OUT/'role_angular.npz',a=A.numpy(),ap_hash=ap_hash,err=err,code=io.sha(__file__),ck=io.sha(ck),rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
