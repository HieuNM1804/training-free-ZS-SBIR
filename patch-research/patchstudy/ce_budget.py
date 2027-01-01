"""Post-hoc diagnostic using labels. No choice computed here is used for inference."""
from ce_rivaleval import NAMES, checked
from ce_rivals import *

def hit_ceiling(g,b,k):
    # Independent swaps vs either all or none per sketch, for precision only.
    spare=np.minimum(g,b)
    all_or_none=(g-b).clip(min=0)
    assert np.array_equal(g,all_or_none+spare)
    return dict(independent=int(g.sum()),joint=int(all_or_none.sum()),
                diff_pp=float(spare.mean()*100/k),share=float(all_or_none.sum()/max(1,g.sum())),
                mixed=int(((g>0)&(b>0)).sum()))

def contribution(delta,p):
    plus=delta.clip(min=0)
    return [float(plus.mean()),float((-delta).clip(min=0).mean()),
            float(plus[p<10].sum()/len(p)),float(plus[p==0].sum()/len(p))]

def anatomy(j,name,L,Y,v):
    meta=json.loads(Path(f'ce_decision_{j}.json').read_text())[name]
    path=f'ce_paired_{name}{j}.npz'
    src=f'ce_ordered_{name}{j}.npy'
    checked(src,meta['rank'])
    checked(path,meta['flags'])
    z=np.load(path)
    g=L[z['ids']].cpu().numpy()
    y=Y.cpu().numpy()
    tail=z['tail'].astype(np.int32)
    n,k=tail.shape
    order=np.load(src,mmap_mode='r')
    valid=tail>0
    eligible=valid&(z['log_ratio']>0)
    accept=eligible&(z['scores'][:,:,0]>0)
    row=np.arange(n)[:,None]
    a=g[order[:,:k]]==y[:,None]
    b=g[order[row,tail]]==y[:,None]
    ref=np.load(f'ce_rivals_local_{name}{j}.npz')['x']
    p=v[:,0,2]
    assert np.allclose(a.mean(1)*100,p,atol=1e-5)
    out={'n':n,'k':k,'miss':int((p<10).sum()),'zero':int((p==0).sum())}
    for key,mask,counts in [
        ('all',valid,ref[:,3:6]),('reversed',eligible,v[:,NAMES.index('flip'),3:]),
        ('real',accept,v[:,NAMES.index('real'),3:])]:
        good=(mask&~a&b).sum(1)
        bad=(mask&a&~b).sum(1)
        assert np.array_equal(np.stack([good,bad,mask.sum(1)],1),counts)
        out[key]=hit_ceiling(good,bad,k)
        out[key]['can_recover_zero']=int(((p==0)&(good>0)).sum())
        out[key]['can_help_miss']=int(((p<10)&(good>0)).sum())
    for key,d in [('real',v[:,1,0]),('reversed',v[:,NAMES.index('flip'),0]),('all',ref[:,2])]:
        out[key]['ap']=contribution(d-v[:,0,0],p)
    return out

@t.inference_mode()
def study_budget(j):
    L,Y=target(j)
    fn=f'ce_aprival{j}.npz'
    assert digest(fn)==json.loads(Path(f'ce_rivaleval_{j}.json').read_text())['sha']
    scores=np.load(fn)
    assert np.array_equal(scores['y'],Y.cpu().numpy())
    out={}
    # Same w, same deletion, but evaluate the complete alternative ranking.
    # Check equality of top-k membership changes before comparing any AP.
    V,m,F,A,G,T,Q,B=load(j)
    for name,ids,source,k in panels(G,T):
        v=scores[name]
        r=anatomy(j,name,L,Y,v)
        M,w=panel(G,T,Q,ids,source,k)
        z=np.load(f'ce_paired_{name}{j}.npz')
        assert np.array_equal(ids,z['ids']) and np.array_equal(z['w'],w.cpu().numpy())
        order=np.load(f'ce_ordered_{name}{j}.npy',mmap_mode='r')
        tails=z['tail']
        values=[]
        for i in range(0,len(Y),128):
            sl=slice(i,i+128)
            alt=post(Q[sl],T).scatter_(1,w[sl,None],0.)@M.T
            ranking=alt.argsort(dim=1,descending=True,stable=True)
            base=order[sl]
            tail=tails[sl]
            first=base[:,:k].copy()
            u,l=np.where(tail>0)
            first[u,l]=base[u,tail[u,l]]
            assert np.array_equal(np.sort(first,axis=1),ranking[:,:k].sort(1).values.cpu().numpy())
            values.append(grade_order(ranking,L[ids],Y[sl],j,k).cpu())
        del M
        alt=t.cat(values).numpy().astype(float)
        r['rerank']=contribution(alt[:,0]-v[:,0,0],v[:,0,2])
        out[name]=r
        print('checked',j,name,flush=True)
    out['ap_fields']=['mean_positive_delta','mean_negative_magnitude','positive_from_misses','positive_from_zero']
    save('ce_budget',j,out)

if __name__=='__main__':
    init()
    for j in '12':study_budget(j)
    print('DONE')
