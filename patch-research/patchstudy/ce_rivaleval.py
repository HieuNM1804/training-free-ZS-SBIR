"""Post-inference evaluation of disjoint swaps. No labels in decision_masks."""
from ce_rivals import grade_order, target
from selcore import *

RULES=['real','fp','native','mean','shuffle','mix42','mix43','mix44','flip']
NAMES=['qg',*RULES,*['same_'+k for k in RULES[1:]]]

def decision_masks(tail,log_ratio,scores):
    valid=(tail>0)&(log_ratio>0)
    raw=(scores>0)&valid.unsqueeze(2)
    n=raw[:,:,0].sum(1)
    # Equal counts per sketch. Never use the host class or AP.
    values=t.cat([scores[:,:,1:],log_ratio.unsqueeze(2)],2)
    order=values.masked_fill(~valid.unsqueeze(2),-t.inf).argsort(dim=1,descending=True,stable=True)
    rank=t.empty_like(order).scatter_(1,order,t.arange(order.size(1),device=tail.device)[None,:,None].expand_as(order))
    matched=rank<n[:,None,None]
    assert (matched.sum(1)==n[:,None]).all() and not (matched&~valid.unsqueeze(2)).any()
    return t.cat([t.zeros_like(valid)[:,:,None],raw,valid[:,:,None],matched],2)

def apply_swap(order,tail,flag):
    row,left=flag.nonzero(as_tuple=True)
    right=tail[row,left]
    assert (right>=tail.shape[1]).all()
    result=order.clone()
    result[row,left]=order[row,right]
    result[row,right]=order[row,left]
    return result

def batch(order,tail,ratio,scores,L,y,j):
    n,k=tail.shape
    flags=decision_masks(tail,ratio,scores)
    assert flags.size(2)==len(NAMES)
    live=tail>0
    assert not ((tail.sort(1).values.diff(dim=1)==0)&(tail.sort(1).values[:,1:]>0)).any()
    assert (tail[live]>=k).all() and (tail[live]<order.size(1)).all()
    first=order[:,:k]
    second=order.gather(1,tail)
    ok1=L[first]==y[:,None]
    ok2=L[second]==y[:,None]
    good=(~ok1&ok2)&live
    bad=(ok1&~ok2)&live
    rows=[]
    for z,flag in enumerate(flags.unbind(2)):
        rank=apply_swap(order,tail,flag)
        m=grade_order(rank,L,y,j,k)
        plus=(good&flag).sum(1)
        loss=(bad&flag).sum(1)
        if z==0:base=m[:,2]
        assert (m[:,2]-base-(plus-loss)*(100/k)).abs().max()<1e-4
        rows.append(t.cat([m,t.stack([plus,loss,flag.sum(1)],1)],1))
    return t.stack(rows,1).cpu()

def checked(path,sha):
    with open(path,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha

def panel_result(j,name,L,Y):
    meta=json.loads(Path(f'ce_decision_{j}.json').read_text())[name]
    src=f'ce_ordered_{name}{j}.npy'
    aux=f'ce_paired_{name}{j}.npz'
    checked(src,meta['rank']);checked(aux,meta['flags'])
    order=np.load(src,mmap_mode='c')
    z=np.load(aux); ids=z['ids']
    ref=np.load(f'ce_rivals_local_{name}{j}.npz')
    assert np.array_equal(z['w'],ref['w'])
    tail=t.tensor(z['tail'],device='cuda').long()
    ratio=t.tensor(z['log_ratio'],device='cuda')
    scores=t.tensor(z['scores'],device='cuda')
    rows=[]
    for i in range(0,len(order),128):
        b=slice(i,i+128)
        root=t.tensor(order[b],device='cuda').long()
        if i==0:assert (root.sort(1).values==t.arange(len(ids),device='cuda')).all()
        rows.append(batch(root,tail[b],ratio[b],scores[b],L[ids],Y[b],j))
    a=t.cat(rows).numpy().astype(float)
    assert a.shape==(len(Y),len(NAMES),6)
    assert np.allclose(a[:,0,0],ref['x'][:,0],atol=1e-4)
    assert a[:,NAMES.index('flip'),5].sum()==meta['reversed']
    print('evaluated',j,name,flush=True)
    return a

def summarize(a,y):
    real=a[:,1];qg=a[:,0];delta=real[:,0]-qg[:,0]
    hard=qg[:,2]<10
    out={'base':qg[:,:3].mean(0).tolist(),'real':real[:,:3].mean(0).tolist(),
         'counts':real[:,3:].sum(0).tolist(),'delta':ci(delta,y),
         'wins_losses':[int((delta>1e-5).sum()),int((delta< -1e-5).sum())],
         'hit_delta':ci(real[:,2]-qg[:,2],y),
         'miss':[int(hard.sum()),float(qg[hard,0].mean()),float(real[hard,0].mean())],
         'ap':a[:,:,0].mean(0).round(5).tolist()}
    for k in ['fp','native','mean','shuffle','mix','flip']:
        names=['same_'+k] if k!='mix' else ['same_mix42','same_mix43','same_mix44']
        ctrl=a[:,[NAMES.index(z) for z in names]].mean(1)
        assert np.allclose(ctrl[:,5],real[:,5])
        out['vs_'+k]=[round(x,5) for x in ci(real[:,0]-ctrl[:,0],y)]
    return out

def run(j):
    L,Y=target(j);y=Y.cpu().numpy()
    full,ab,ba=[panel_result(j,n,L,Y) for n in ('full','ab','ba')]
    z=np.load(f'ce_apminimal{j}.npz')
    assert np.array_equal(z['y'],y) and np.allclose(full[:,0,:3],z['qg'],atol=.0001)
    out={'rules':NAMES,'full':summarize(full,y),'held':summarize((ab+ba)/2,y)}
    for key,v in [('ab',ab),('ba',ba)]:
        out[key]=[float(v[:,0,0].mean()),float(v[:,1,0].mean()),*v[:,1,3:].sum(0).tolist()]
    np.savez_compressed(f'ce_aprival{j}.npz',full=full,ab=ab,ba=ba,y=y)
    out['sha']=digest(f'ce_aprival{j}.npz')
    save('ce_rivaleval',j,out)

if __name__=='__main__':
    init()
    for j in '12':
        for _ in range(180):
            log=Path('ce_decision.log').read_text()
            if 'Traceback' in log: raise RuntimeError(log[-350:])
            if f'ce_decision_{j}.json' in log: break
            time.sleep(5)
        else:raise TimeoutError('Waiting for completed decisions')
        assert digest(f'ce_decision_{j}.json') in log
        run(j)
    print('DONE')
