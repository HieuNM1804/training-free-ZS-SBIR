"""Retrospective validation of the repeatability metric. No new patch scores."""
from ink_verify import labels as repeat_labels
from cr_ballot import file_hash,wait_for
from ce_moments import grade
from ce_diag import loadce,target
from tf_sbir import metrics
from selcore import *

def interval(d,y):
    return np.round(ci(d,np.unique(y,return_inverse=True)[1])[:3],5).tolist()

def describe(h,y,a,fp,drawn,repeat,choice):
    y,a,f,ink,ok,k=(z[h] for z in (y,a,fp,drawn,repeat,choice))
    assert np.all(~ok|ink) and ink.any(1).all()
    best=a.max(1)
    best_ink=np.where(ink,a,-1).max(1)
    best_repeat=np.where(ok,a,-1).max(1)
    has=ok.any(1)
    improving=best>f
    selected=a[np.arange(len(a))[:,None],k[:,:2]]
    uniform=(a*ink).sum(1)/ink.sum(1)
    actual=np.column_stack([selected,f,uniform])
    cutoff=np.sort(a,axis=1)[:,-3]
    hits=np.column_stack([selected>=cutoff[:,None],
                          ((a>=cutoff[:,None])&ink).sum(1)/ink.sum(1)])
    def summarize(mask):
        assert mask.any()
        return dict(n=int(mask.sum()),fp=float(f[mask].mean()),best=float(best[mask].mean()),
                    best_ink=float(best_ink[mask].mean()),retained_ink=int((mask&(best==best_ink)).sum()),
                    retained_repeat=int((mask&(best==best_repeat)).sum()),
                    with_repeat=int((mask&has).sum()))
    out=dict(full=summarize(f>=0),no_repeat=summarize(~has),improving=summarize(improving),
             improve_no_repeat=summarize(improving&~has),with_repeat=summarize(has),
             selected=actual.mean(0).tolist(),diff=[interval(actual[:,0]-z,y) for z in actual.T[1:]],
             top3=(100*hits[improving].mean(0)).tolist(),
             repeat_best=float(best_repeat[has].mean()),
             loss_when_available=interval((best-best_repeat)[has],y[has]),
             ink_loss=interval(best-best_ink,y))
    return out

@t.inference_mode()
def run(j):
    out={}
    prev=wait_for('ink_measure',j)
    sc=wait_for('ink_scores',j)
    prop=wait_for('cr_propose',j)
    orig=wait_for('cr_grade',j)
    for p,h in [(f'ce_tokens{j}.npy',prop['tokens']),(f'photo{j}.npy',prop['photos']),
                (f'ink_frozen{j}.npz',sc['frozen']),(f'cr_local{j}.npz',orig['sha'])]:
        assert file_hash(p)==h
    V,m=loadce(j)
    z=np.load(f'ink_frozen{j}.npz')
    ink=z['values'][:,3]>0
    top=z['top']
    recorded=np.load(f'cr_local{j}.npz')
    L,Y=target(j)
    y=Y.cpu().numpy()
    assert np.array_equal(recorded['y'],y)
    rank=recorded['full']
    hard=(rank[:,-1,2]==0)&(rank[:,-2,2]==0)
    a,b=repeat_labels(j,L.cpu().numpy(),int(L.max())+1)
    repeat=(a==b)&(a==y[:,None])&ink
    blocks=[]
    for i in range(0,len(V),96):
        sl=slice(i,i+96)
        blocks.append(grade(V[sl].cuda(),m.G,L,Y[sl],j).cpu())
        if i%1920==0:print('AP',j,i,len(y),flush=True)
    scores=t.cat(blocks).numpy().astype(float)
    fp,ap=scores[:,0],scores[:,1:]
    # KD-SBIR checks on the original order using distinct scores to express ties.
    ids=np.linspace(0,len(y)-1,32).astype(int)
    p=t.tensor(np.c_[np.zeros(len(ids),dtype=int),1+top[ids,0],1+top[ids,1]])
    order=(V[ids[:,None],p].cuda()@m.G.T).argsort(dim=-1,descending=True,stable=True).flatten(0,1).cpu()
    u=t.empty(order.shape)
    u.scatter_(1,order,t.linspace(.9,-.9,len(L)).expand_as(order))
    other=metrics.evaluate_batch(list(zip(u,Y.cpu()[ids].repeat_interleave(3))),L.cpu(),
                                0 if j=='1' else 200,100 if j=='1' else 200)
    diff=np.abs(other[:,0].numpy()*100-scores[ids[:,None],p.numpy()].ravel())
    assert diff.max()<.001,float(diff.max())
    out.update(kd_n=len(diff),kd_max=float(diff.max()),selected_columns=['pixel','fp_cos','fp','uniform'],
               top3_columns=['pixel','fp_cos','uniform'])
    for name,mask in [('all',np.ones(len(y),bool)),('miss',hard)]:
        result=describe(mask,y,ap,fp,ink,repeat,top)
        assert result['full']['n']==prev[name]['n']
        assert result['with_repeat']['n']==prev[name]['positive']
        assert abs(result['full']['fp']-orig['full'][name]['means'][4][0])<.005
        out[name]=result
    save('ink_check',j,out)

if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
