"""Diagnostic decomposition of frozen patch lists. Labels used for measurement only."""
from cr_grade import read_rank,groups,leader,interval
from cr_ballot import panels,wait_for,file_hash
from ce_diag import target
from selcore import *

COLUMNS=['same_photo_true','same_photo_wrong','other_photo_true','other_photo_wrong',
         'leader','two_individual','n_individual','n_individual_best_wrong',
         'any_hit_pct','same_photo_hit_pct','votes_true_pct','any_individual_leader_pct',
         'n_patch_at_least_one_positive','n_patch_top1_correct']

def summation(ids,c,weights=None):
    # Integer counts. No class codes participate in the production of rankings.
    out=t.zeros((*ids.shape[:-1],c),dtype=t.int64,device=ids.device)
    return out.scatter_add_(-1,ids,t.ones_like(ids) if weights is None else weights)

def decompose(ix,gl,y,nc):
    n,r,p,k=ix.shape
    idx=ix.reshape(n*r,p,k)
    Y=y.repeat_interleave(r).long()
    row=t.arange(len(Y),device=y.device)
    assert (idx.sort(-1).values.diff(dim=-1)>0).all()
    c=summation(gl[idx].long(),nc)
    per=summation(idx.flatten(1),len(gl))
    assert (per<=p).all() and (c.sum(-1)==k).all()
    same=summation(gl.long().expand(len(Y),-1),nc,per*(per-1)//2)
    # All pairs of votes from different patches, same class, possibly same photo.
    byclass=c.sum(1)
    both=(byclass.square()-c.square().sum(1))//2
    diff=both-same
    assert (diff>=0).all()
    den=(p*(p-1)//2)*k*k
    assert (both.sum(1)<=den).all()
    s=same[row,Y]
    q=diff[row,Y]
    first=leader(diff)
    individual=leader(c)
    which=summation((individual+1).long(),nc+1)[:,1:]
    good=which[row,Y]
    which[row,Y]=0
    allhit=c[row,:,Y]
    assert (allhit.sum(1)==byclass[row,Y]).all()
    assert ((s>0)==(((per>1)&(gl[None,:]==Y[:,None])).any(1))).all()
    stats=t.stack([s*100./den,(same.sum(1)-s)*100./den,q*100./den,
        (diff.sum(1)-q)*100./den,first,(good>=2)*100,good,which.amax(1),
        (byclass[row,Y]>0)*100,(s>0)*100,byclass[row,Y]*(100./(p*k)),
        (good>0)*100,(allhit>0).sum(1),
        (gl[idx[:,:,0]]==Y[:,None]).sum(1)],1)
    return stats.reshape(n,r,-1).cpu()

def led(a,b,y):
    t0=y[:,None]
    # Columns include the real list, the 3 rotations, or the retrieval baselines.
    assert a.shape==b.shape
    return np.stack([a==t0,(a!=t0)&(a>=0),a<0,
                     (a==b)&(a==t0),(a==b)&(a>=0)&(a!=t0)],-1)*100.

def head(z,mask,y,idx=0):
    right=z[mask,idx]
    mixed=z[mask,idx+1:idx+4].mean(1)
    return dict(real=right.mean(0).round(7).tolist(),mix=mixed.mean(0).round(7).tolist(),
                diff95=[interval(x,y[mask]) for x in (right-mixed).T])

def describe(key,other,direct,mask,y):
    # Exclude raw class ID from all summaries.
    z=key.copy()
    a,b=z[:,:,4].copy(),other[:,:,4]
    z[:,:,4]=(a==y[:,None])*100
    out=dict(n=int(mask.sum()),pairs=head(z,mask,y),
             class_lead=head(led(a,b,y),mask,y))
    r,v=direct
    u=led(r[:,:,5],v[:,:,5],y)
    out['top_k_lead']={name:head(u,mask,y,idx) for name,idx in [('excess',0),('raw',4)]}
    for name,idx in [('fp',8),('qg',9)]:
        out['top_k_lead'][name]=u[mask,idx].mean(0).round(6).tolist()
    return out

def run(j):
    grades=wait_for('cr_grade',j)
    prop=wait_for('cr_propose',j)
    L,Y=target(j)
    fn=f'cr_local{j}.npz'
    assert file_hash(fn)==grades['sha']
    frozen=np.load(fn)
    y=Y.cpu().numpy()
    assert np.array_equal(y,frozen['y'])
    data={}
    for key,(ids,k) in panels(len(L)).items():
        ix=read_rank(f'cr_indices_{key}{j}.npy',prop[key]['sha'])
        vals=[]
        for i in range(0,len(Y),96):
            sl=slice(i,i+96)
            z=t.tensor(ix[sl],device='cuda',dtype=t.long)
            vals.append(decompose(z,L[ids],Y[sl],int(L.max())+1))
        data[key]=t.cat(vals).numpy().astype(float)
        print('decomposed',j,key,flush=True)
    out=dict(columns=COLUMNS.copy(),lead_fields=['correct','wrong','tie','correct_both','same_wrong_both'])
    out['columns'][4]='fraction_class_leader_correct'
    for label,src,dest in [('full','full','full'),('ab','a','b'),('ba','b','a')]:
        out[label]={}
        for subgroup,mask in groups(frozen[src]).items():
            out[label][subgroup]=describe(data[dest],data[src],(frozen[dest],frozen[src]),mask,y)
    # Unconditional cross-half recurrence and recurrence on the original fixed cohort.
    out['repeat']={}
    for subgroup,mask in groups(frozen['full']).items():
        out['repeat'][subgroup]=describe(data['a'],data['b'],(frozen['a'],frozen['b']),mask,y)
    path=f'cr_class_local{j}.npz'
    np.savez_compressed(path,**data,y=y)
    out['sha']=file_hash(path)
    save('cr_classes',j,out)

if __name__=='__main__':
    init()
    for j in '12': run(j)
    print('DONE')
