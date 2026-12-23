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
    tag=Path(__file__).stem;B=tag=='role_bpatchanchor';reader=wb.setup();r,c=nt.cached();t.set_num_threads(2)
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
        checks.append(err);out.append(((R.flatten(0,1)@Gn.T).view(n,49,-1)**2).mean(1).cpu());base.append(k)
        del P,R,C
        if j%2048==0 or j==14179:print(tag,j,flush=True)
    keys=t.cat(base);energy=t.cat(out);del out,base
    y=y.cpu();g=labels.cpu();u=y.numpy();s=r['s'];rng=np.random.default_rng(42)
    donors=np.zeros((len(s),3),int);donors[:,0]=np.arange(len(s))
    for j in range(25):
        ii=np.where(u==j)[0];donors[ii,2]=rng.choice(np.where(u!=j)[0],len(ii))
        for a in np.unique(s[ii]):
            ix=ii[s[ii]==a];donors[ix,1]=rng.choice(ii[s[ii]!=a],len(ix))
    assert np.all(s[donors[:,1]]!=s) and np.all(u[donors[:,1]]==u) and np.all(u[donors[:,2]]!=u)
    for j in range(len(s)):
        while True:
            x=rng.integers(len(s))
            if u[x]==u[j] and s[x]!=s[j] and s[x]!=s[donors[j,1]]:break
        donors[j,2]=x
    out=[];base=[]
    for j in range(0,len(s),64):
        span=slice(j,j+64);y0=y[span];base.append(metric.evaluate.batched_metrics(keys[span],y0,g,0,100)[:,0]);row=[]
        for anchor in donors[span].T:
            k=keys[anchor]
            idx=((k+1)*.5).topk(len(g),1).indices;hit=g[idx]==y0[:,None];loc=t.arange(len(g))[None,:].expand_as(idx)
            left=t.where(hit,-1,loc).cummax(1).values;right=t.where(hit,len(g),loc).flip(1).cummin(1).values.flip(1)
            valid=hit&(left>=0)&(right<len(g));cnt=valid.sum(1);assert cnt.min()>0
            row.append(cnt)
            for donor in donors[span,:2].T:
                z=energy[donor].gather(1,idx);w=t.zeros_like(cnt)
                for near in (left.clamp_min(0),right.clamp_max(len(g)-1)):
                    other=z.gather(1,near);w+=((1+(z>other).long()-(z<other).long())*valid).sum(1)
                row.append(w)
        out.append(t.stack(row,1));assert max(v.max().item() for v in row)<32767
    diff=abs(t.cat(base).numpy()-r['B' if B else 'N'][:,0]);print('diff',diff.max(),diff.mean())
    np.savez_compressed(io.OUT/(tag+'.npz'),values=t.cat(out).short().numpy(),donors=donors.astype(np.int16),check=t.stack(checks).amax(0).cpu().numpy(),err=diff.max(),mae=diff.mean(),code=io.sha(__file__),base=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA)
if __name__=='__main__':run()
