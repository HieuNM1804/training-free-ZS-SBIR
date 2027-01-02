"""Matching with no text at inference. Text is used only by controls."""
from pair_language import *
from encoder import center
import torch.nn.functional as F
import os,hashlib


def bank(m):
    # Same projected basis as the final MLP writes, before row-wise normalization.
    beta=float(t.jit.load(os.environ['FP_CLIP'],map_location='cpu').state_dict()['logit_scale'].double().exp())
    cols=m.L[11].mlp.c_proj.weight.T.double()
    a=F.normalize((center(cols)*m.v.ln_post.weight.double())@m.v.proj.double(),dim=1)
    assert a.shape==(3072,512) and (a.norm(dim=1)-1).abs().max()<1.e-10
    rng=np.random.default_rng(42)
    u,r=np.linalg.qr(rng.normal(size=(512,512)))
    v=a@t.tensor(u*np.sign(np.diag(r)),device=a.device)
    assert (a@a.T-v@v.T).abs().max()<1.e-10
    return a,v,beta


def code(x,a,beta):
    s=beta*(x.double()@a.T)
    return (s.softmax(1),(-s).softmax(1),F.normalize(center(s),dim=1))


def score(f,Q,_,h,B,T,banks):
    a,v,beta=banks
    proj,neg,linear=code(f,a,beta)
    P,M,L=code(h,a,beta)
    score=dict(fp=f@h.T,visual=proj@P.T,sign=neg@M.T,linear=linear@L.T,
               rotation=code(f,v,beta)[0]@code(h,v,beta)[0].T)
    for key,y,x,b in [('p376',Q,B,90),('fixed_text',f,h,beta)]:
        p=((x.double()*b)@T.T).softmax(1)
        buf=[]
        for z in y.split(384):
            buf.append(((z.double()*b)@T.T).softmax(1)@p.T)
        score[key]=t.cat(buf)
        del p,buf
    return score


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    old=earlier(j,sha,'error_triad')
    T=T.double()
    a,v,b=bank(m)
    ident=hashlib.sha256(a.cpu().numpy().tobytes()).hexdigest()
    print(j,'bank',b,ident,flush=True)
    fn=lambda *args:score(*args,(a,v,b))
    s=fn(f,Q,None,h,B,T)
    ck=shots(j,m,fn,s,T)
    rows,ranks,metrics,maps,L,Y=grade(j,s)
    del s
    for k in ('fp','p376'):
        assert abs(np.subtract(metrics[k],old['metrics'][k])).max()<1.e-6
    y=Y.cpu().numpy()
    dif={k:deltas(z-maps['fp'],y) for k,z in maps.items() if k!='fp'}
    comp={k:deltas(maps['visual']-z,y) for k,z in maps.items() if k!='visual'}
    z=maps['visual'][:,0]-maps['fp'][:,0]
    print(j,'delta',dif['visual'][0],'rotate',comp['rotation'][0],flush=True)
    record('visual_codes',j,sha,ck,metrics,rows,ranks,L,Y,start,vs_fp=dif,vs_control=comp,
          oracle_delta_fp_or_visual=interval(np.maximum(z,0),y),dictionary=ident,beta=b,bootstrap_by_class=10000)


if __name__=='__main__':main(run)
