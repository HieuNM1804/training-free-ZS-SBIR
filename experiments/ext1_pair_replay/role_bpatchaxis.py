"""Position-conditional last-block values and moment-matched controls. Diagnostic only."""
import os
from pathlib import Path
from torch.nn import functional as F
from .role_ztrace import io,t,np,metric,nt,wb
from .role_b1inverse import pv

def rotation():
    rng=np.random.default_rng(42)
    q,_=np.linalg.qr(np.column_stack([np.ones(49),rng.normal(size=(49,48))]))
    rot,r=np.linalg.qr(rng.normal(size=(48,48)))
    U=q[:,1:];R=U@(rot*np.sign(np.diag(r)))@U.T+1/49
    assert abs(R.sum(0)-1).max()<1e-12 and abs(R.T@R-np.eye(49)).max()<1e-12
    return t.from_numpy(R).cuda()

def extract(reader,c):
    v=reader.visual;last=reader.blocks[-1];att=last.attn;R=rotation();j=0
    def project(z):return F.normalize(v.ln_post(z)@v.proj,dim=-1)
    for z in wb.image_states(reader,io.paths()[0]):
        z=reader.blocks[-2](z);n=z.shape[1];buf=[]
        h=last.ln_2.register_forward_pre_hook(lambda _,x:buf.append(x[0][0].clone()))
        try:base=project(last(z)[0])
        finally:h.remove()
        assert t.equal(base,c['q'][j:j+n].cuda());j+=n
        x=buf[0];inp=F.linear(last.ln_1(z),att.in_proj_weight,att.in_proj_bias)
        Q,K,V=[b.transpose(0,1).reshape(n,50,12,64).transpose(1,2) for b in inp.chunk(3,-1)]
        a=((Q[:,:,:1]@K.mT)/8).softmax(-1);check=z[0]+att.out_proj((a@V).flatten(1))
        r=a[:,:,:,1:].sum(-1,True);p=(V[:,:,1:]*r+a[:,:,:,:1]*V[:,:,:1]).transpose(1,2).flatten(2)
        P=z[0][:,None]+att.out_proj(p);U=P.mean(1,True);O=(R@P.double()).float()
        err=t.stack([(check-x).abs().max(),(U-O.mean(1,True)).abs().max()])
        assert err.max()<5e-5
        f=t.cat((U,P,O),1);f=project(f+last.mlp(last.ln_2(f)))
        yield t.cat((base[:,None],f),1),a[:,:,0,1:].sum(1).argmax(1),err
    assert j==14179

@t.inference_mode()
def run():
    tag=Path(__file__).stem;B=tag=='role_bpatchaxis';reader=wb.setup();r,c=nt.cached();t.set_num_threads(2)
    G=c['g'].cuda();labels=t.from_numpy(r['g']).cuda();y=labels[r['s']]
    if B:m=pv.rebuild(*c['W'])
    else:
        X,T=c['N'].cuda();G=(100*(G@T.T)).softmax(1)
    Gn=F.normalize(G,dim=1);out=[];checks=[];base=[];j=0
    for Z,_,err in extract(reader,c):
        n=len(Z);span=slice(j,j+n);j+=n
        def encode(q):return pv.query(m,q,601,30.) if B else (100*(q@X.T)).softmax(1)
        A=encode(Z[:,0].contiguous());k=(A@G.T).cpu()
        P=t.cat([encode(w) for w in Z[:,2:51].flatten(0,1).split(256)]).view(n,49,-1)
        U=P.mean(1,True);H=F.normalize(U,dim=2);D=F.normalize(A[:,None]-(A[:,None]*H).sum(2,True)*H,dim=2)
        C=P-U;R=C-(C*H).sum(2,True)*H-(C*D).sum(2,True)*D
        checks.append(err);e=[((v.flatten(0,1)@Gn.T).view(n,49,-1)**2).mean(1).cpu() for v in (C,R)]
        y0=y[span].cpu();g=labels.cpu();base.append(metric.evaluate.batched_metrics(k,y0,g,0,100)[:,0])
        idx=((k+1)*.5).topk(len(g),1).indices;hit=g[idx]==y0[:,None];loc=t.arange(len(g))[None,:].expand_as(idx)
        left=t.where(hit,-1,loc).cummax(1).values;right=t.where(hit,len(g),loc).flip(1).cummin(1).values.flip(1)
        valid=hit&(left>=0)&(right<len(g));cnt=valid.sum(1);assert cnt.min()>0
        row=[cnt/hit.sum(1)]
        for v in e:
            z=v.gather(1,idx);l=z.gather(1,left.clamp_min(0));h=z.gather(1,right.clamp_max(len(g)-1))
            def win(a):return ((1+(z>a).float()-(z<a).float())*valid).sum(1)/cnt/2
            a=[]
            for b,w in zip(z,hit):
                yes=b[w];no=b[~w].sort().values
                a.append((t.searchsorted(no,yes)+t.searchsorted(no,yes,right=True)).float().mean()/(2*len(no)))
            row.extend((win(l),win(h),t.stack(a)))
        out.append(t.stack(row,1));del R,P,C,e
        if j%2048==0 or j==14179:print(tag,j,t.cat(out).mean(0),flush=True)
    diff=abs(t.cat(base).numpy()-r['B' if B else 'N'][:,0]);print('diff',diff.max(),diff.mean())
    np.savez_compressed(io.OUT/(tag+'.npz'),values=t.cat(out).numpy(),check=t.stack(checks).amax(0).cpu().numpy(),err=diff.max(),mae=diff.mean(),code=io.sha(__file__),base=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA)
if __name__=='__main__':run()
