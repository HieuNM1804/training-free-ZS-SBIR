"""Pair diagnostics. Labels enter only after computing similarities."""
from common import *
import torch.nn.functional as F

def readfeat(key):return t.tensor(np.load(key+'.npy'),device='cuda')
def metadata():
    m=np.load('eval.npz'); a,b=m['ql'],m['pl'];ids={(int(c),x):i for i,(c,x) in enumerate(zip(b,m['photos']))}
    source=np.array([ids[int(c),q.rsplit('-',1)[0]] for c,q in zip(a,m['queries'])])
    return m,t.tensor(a).cuda(),t.tensor(b).cuda(),t.tensor(source).cuda()

def predict(q,g):return q@g.T

def pairs(s,l,p,src):
    x=[];e=[]
    for i,b in enumerate(s.split(384)):
        j=slice(384*i,384*i+len(b)); ispos=l[j,None]==p[None]; isneg=~ispos
        ispos.scatter_(1,src[j,None],False)
        x.append(b.masked_fill(~isneg,-9).topk(20,1).indices)
        e.append(b.masked_fill(~ispos,-9).topk(20,1).indices)
    return t.cat(x),t.cat(e)

def assess(split,s,l,p,src,hn,hp):
    mk,pk=(0,100) if split=='sketchy_1' else (200,200)
    assert t.isfinite(s).all()
    diag=[];aps=[]
    for i,b in enumerate(s.split(256)):
        j=slice(i*256,i*256+len(b)); u=l[j];true=u[:,None]==p[None];order=b.argsort(dim=1,descending=True,stable=True)
        ranked_true=true.gather(1,order);n=ranked_true[:,:200].sum(1)
        z=ranked_true[:,:(mk or len(p))].float();rank=t.arange(1,z.shape[1]+1,device=z.device)
        ap=(z*z.cumsum(1)/rank).sum(1)/z.sum(1).clamp_min(1);pr=ranked_true[:,:pk].float().mean(1)
        a=b.gather(1,src[j,None]).flatten(); ix=true.clone();ix.scatter_(1,src[j,None],False)
        pos=(ix*b).sum(1)/ix.sum(1);neg=(~true*b).sum(1)/(~true).sum(1)
        wrong=b.gather(1,hn[j]);right=b.gather(1,hp[j]);h=wrong.mean(1)
        diag.append(t.stack([ap*100,pr*100,n.float(),a,pos,neg,h,right.mean(1),pos-h,a-h,(a[:,None]>wrong).float().mean(1)*100,((right[:,:,None]>wrong[:,None,:]).float().mean((1,2)))*100,ranked_true[:,0].float()*100],1).cpu().numpy())
    return np.concatenate(diag)

def ref_eval(s,l,p,split,all_rows=False):
    ix=np.arange(len(l)) if all_rows else np.linspace(0,len(l)-1,128,dtype=int)
    mk,pk=(0,100) if split=='sketchy_1' else (200,200)
    rows=(row for j in range(0,len(ix),128) for row in ranked(s[ix[j:j+128]]).cpu())
    exact=t.cat(list(metrics.metric_batches(zip(rows,l[ix].cpu(),strict=True),p.cpu(),mk,pk,1))).numpy()*100
    return ix,exact

def summarize(key,split,q,g,l,p,src,hn,hp,store,full=False):
    s=predict(q,g);a=assess(split,s,l,p,src,hn,hp); ix,exact=ref_eval(s,l,p,split,full)
    err=np.abs(a[ix,:2]-exact).max();assert err<.0002,err
    store[key]=a; stat=a.mean(axis=0,dtype=float); gap=(q.mean(0)-g.mean(0)).norm().item()
    log(key,stat[:2].round(4),round(gap,5),int((a[:,2]==0).sum()),'verified',len(ix),float(err))
    return gap

@t.inference_mode()
def run_base(split):
    m,l,p,src=metadata(); q=readfeat('q_fp');g=readfeat('p_fp');hn,hp=pairs(predict(q,g),l,p,src);store={};gaps={}
    for key in ['fp','clip']:
        gaps[key]=summarize(key,split,readfeat('q_'+key),readfeat('p_'+key),l,p,src,hn,hp,store,True)
    np.savez('scores0.npz',**store);Path('gaps0.json').write_text(json.dumps(gaps));log('done')
if __name__=='__main__':run_base(sys.argv[1])
