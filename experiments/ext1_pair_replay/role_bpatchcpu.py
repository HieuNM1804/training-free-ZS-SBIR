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

def ap(score,truth):
    idx=((score+1)*.5).topk(score.size(1),1).indices
    hit=truth.gather(1,idx)
    return ((hit.cumsum(1,dtype=t.float32)/t.arange(1,idx.size(1)+1,device='cuda'))*hit).sum(1)/hit.sum(1)

@t.inference_mode()
def run():
    tag=Path(__file__).stem;B=tag=='role_bpatchcpu';reader=wb.setup();r,c=nt.cached();t.set_num_threads(2)
    G=c['g'].cuda();labels=t.from_numpy(r['g']).cuda();y=labels[r['s']]
    if B:m=pv.rebuild(*c['W'])
    else:
        X,T=c['N'].cuda();G=(100*(G@T.T)).softmax(1)
    halves=t.from_numpy(np.random.default_rng(42).permutation(17100)).cuda().chunk(2)
    rows=[];checks=[];ab=[];j=0;compare=[]
    for Z,peak,err in extract(reader,c):
        n=len(Z);inds=y[j:j+n];ys=inds.repeat_interleave(100);scores=[]
        for z in Z.flatten(0,1).split(64):
            q=pv.query(m,z,601,30.) if B else (100*(z@X.T)).softmax(1)
            scores.append(q@G.T)
        scores=t.cat(scores);a=[]
        def cpuap(score,y,g):
            return t.cat([metric.evaluate.batched_metrics(z,w,g.cpu(),0,100)[:,0] for z,w in zip(score.cpu().split(128),y.cpu().split(128))]).cuda()
        for h in halves:a.append(cpuap(scores[:,h],ys,labels[h]).view(n,100))
        am=t.stack(a,2);A,U=am[:,0],am[:,1];ans=[A.mean(1),U.mean(1)]
        for M in (am[:,2:51],am[:,51:]):
            def transfer(u):
                top=u.argmax(1);other=u.flip(2).gather(1,top[:,None]).squeeze(1)
                return other.mean(1),(top[:,0]==top[:,1]).float()
            pick,agree=transfer(M);keep,_=transfer(t.cat((A[:,None],M),1))
            ans.extend((pick,keep,M.mean((1,2)),agree,M[t.arange(n),peak].mean(1)))
        baseline=Z[:,0].contiguous()
        bq=pv.query(m,baseline,601,30.) if B else (100*(baseline@X.T)).softmax(1)
        k=bq@G.T
        ab.append(cpuap(k,inds,labels));compare.append(t.stack([ap(k,inds[:,None]==labels),cpuap(scores[::100],inds,labels)],1));rows.append(t.stack(ans,1));checks.append(err);j+=n
        if j%1024==0 or j==14179:print(tag,j,t.cat(rows).mean(0),flush=True)
        del scores
    diff=abs(t.cat(ab).cpu().numpy()-r['B' if B else 'N'][:,0]);print('diff',diff.max(),diff.mean())
    np.savez_compressed(io.OUT/(tag+'.npz'),ev=io.sha(metric.evaluate.__file__),cmp=(t.cat(compare)-t.cat(ab)[:,None]).abs().cpu().numpy(),values=t.cat(rows).cpu().numpy(),check=t.stack(checks).amax(0).cpu().numpy(),err=diff.max(),mae=diff.mean(),code=io.sha(__file__),base=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],wb=io.sha(wb.__file__),ck=io.visual.CHECKPOINT_SHA)
if __name__=='__main__':run()
