"""Evaluate fixed ink scores using frozen lists; no labels go back into selection."""
from cr_ballot import wait_for,panels,file_hash
from cr_classes import summation,leader
from cr_grade import groups,interval,read_rank
from ce_diag import target
from selcore import *

METHODS=['pixel','fp_cos','turn','ink','mix','uniform']
def preferences(idx,L,nc):
    return leader(summation(L[idx].long(),nc))

def both_counts(z,s,t0,y):
    # Stable pluralities only. Empty positions are excluded explicitly.
    valid=z[:,3,:]>0
    repeat=(s==t0)&(s>=0)&valid[:,None,:]
    pos=repeat&(s==y[:,None,None])
    neg=repeat&~pos
    return valid,pos,neg

def auc_rows(score,pos,neg,ink):
    # Compare all pairs, with one half weight on tied scores.
    if len(score)>256:
        return np.concatenate([auc_rows(score[i:i+256],pos[i:i+256],neg[i:i+256],ink[i:i+256])
                               for i in range(0,len(score),256)],0)
    i,j=np.where(pos)
    hit=score[i,:,j][:,:,None]
    other=score[i]
    values=(hit>other).astype(float)+.5*(hit==other)
    where=neg[i]
    row=(values*where[:,None]).sum(2)
    count=where.sum(1)
    row/=np.maximum(count,1)[:,None]
    # Match each positive to its nearest ink mass negative.
    dist=np.abs(ink[i,j,None]-ink[i])
    closest=np.where(where,dist,np.inf).argmin(1)
    near=values[np.arange(len(i)),:,closest]
    out=np.zeros((len(score),score.shape[1],2),float)
    np.add.at(out,i,np.stack([row,near],2))
    out/=np.maximum(pos.sum(1),1)[:,None,None]
    out*=100.
    out[~(pos.any(1)&neg.any(1))]=np.nan
    return out

def summarize(vals,h,y):
    x=vals[h]
    assert len(x)>0 and np.isfinite(x).all()
    return dict(n=len(x),classes=len(np.unique(y[h])),mean=x.mean(0).round(5).tolist(),
             pixel_minus=[interval(x[:,0]-x[:,i],y[h]) for i in range(1,x.shape[1])])

def assess(values,top,s,a,y,subsets):
    valid,pos,neg=both_counts(values,s,a,y)
    assert valid.any(1).all()
    assert np.all(valid[np.arange(len(y))[:,None],top])
    assert np.array_equal(top,np.where(valid[:,None,:],values,-np.inf).argmax(2))
    # Rankings are evaluated on real stable labels first. Reassign labels below.
    real=auc_rows(values,pos[:,0],neg[:,0],values[:,3])
    ok=np.isfinite(real[:,0,0])
    combined=np.concatenate([real[:,:4],real[:,4:].mean(1,keepdims=True),
                             np.full_like(real[:,:1],50.)],1)
    own=np.stack([auc_rows(values[:,4+i:5+i],pos[:,i+1],neg[:,i+1],values[:,3])[:,0,0]
                  for i in range(3)],1)
    eligible=ok&np.isfinite(own).all(1)
    chosen=pos[np.arange(len(y))[:,None],0,top].astype(float)*100.
    odds=np.stack([pos[np.arange(len(y)),h+1,top[:,4+h]] for h in range(3)],1).mean(1)*100
    pick=np.concatenate([chosen[:,:4],chosen[:,4:].mean(1,keepdims=True),
                         (100*pos[:,0].sum(1)/valid.sum(1))[:,None]],1)
    out={}
    for name,subset in subsets.items():
        kept=ok&subset
        cross=eligible&subset
        out[name]=dict(n=int(subset.sum()),positive=int((subset&pos[:,0].any(1)).sum()),
            negative=int((subset&neg[:,0].any(1)).sum()),
            auc=summarize(combined[:,:,0],kept,y),
            near=summarize(combined[:,:,1],kept,y),
            hit=summarize(pick,subset,y),
            own=summarize(np.stack([real[:,0,0],own.mean(1)],1),cross,y),
            own_hit=summarize(np.stack([pick[:,0],odds],1),subset,y))
    return out

def effect(whole,valid,y,mode,h):
    # Whole-gallery lists of unmodified, pixel-permuted and rotated queries.
    m=valid[h,None,:]
    winner=whole[h]
    den=m.sum(2)
    true=winner==y[h,None,None]
    def rates(z):
        per=100*(m&z).sum(2)/den
        return dict(mean=per.mean(0).round(5).tolist(),
                    change=[interval(per[:,i]-per[:,0],y[h]) for i in [1,2]])
    return dict(correct=rates(true),common_wrong=rates((winner==mode)&~true))

def run(j):
    score=wait_for('ink_scores',j)
    prop=wait_for('cr_propose',j)
    grade=wait_for('cr_grade',j)
    blank=wait_for('cr_blank',j)
    repeated=wait_for('cr_minority',j)
    path=f'ink_frozen{j}.npz'
    assert file_hash(path)==score['frozen'] and score['empty_sketch']==0
    z=np.load(path)
    assert file_hash(f'cr_local{j}.npz')==grade['sha']
    prior=np.load(f'cr_local{j}.npz')
    L,Y=target(j)
    y=Y.cpu().numpy()
    assert np.array_equal(y,prior['y'])
    sets=dict(all=np.ones(len(y),dtype=bool),miss=groups(prior['full'])['miss'],
              a=groups(prior['a'])['miss'],b=groups(prior['b'])['miss'])
    nc=int(L.max())+1
    codes={}
    for name,(ids,k) in panels(len(L)).items():
        data=read_rank(f'cr_indices_{name}{j}.npy',prop[name]['sha'])
        if name=='full':views=read_rank(f'ink_candidates{j}.npy',score['proposals'])
        cols=[]
        for i in range(0,len(y),128):
            sl=slice(i,i+128)
            rank=data[sl] if name!='full' else np.concatenate([data[sl,:1],views[sl]],axis=1)
            ix=t.tensor(rank,device='cuda',dtype=t.long)
            cols.append(preferences(ix,L[ids],nc).cpu())
        codes[name]=t.cat(cols).numpy()
        print('read',j,name,flush=True)
    test=((codes['a'][:,0]==y[:,None])&(codes['b'][:,0]==y[:,None])).sum(1)
    assert int((test[sets['miss']]>=2).sum())==repeated['full']['miss']['n2']
    out=assess(z['values'],z['top'],codes['a'],codes['b'],y,sets)
    mode=blank['names'].index(blank['full']['miss']['mode'])
    out['mode']=blank['names'][mode]
    out['conditions']=['unmodified','pixel','turn']
    out['methods']=METHODS
    for name,h in sets.items():
        out[name]['effect']=effect(codes['full'],z['values'][:,3]>0,y,mode,h)
    save('ink_measure',j,out)

if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
