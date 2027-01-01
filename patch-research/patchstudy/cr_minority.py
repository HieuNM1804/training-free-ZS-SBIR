"""Post-hoc repeatability of minority patch preferences. No new retrieval rule."""
from math import comb
from cr_grade import groups,interval,leader,read_rank
from cr_classes import summation
from cr_ballot import panels,wait_for,file_hash
from ce_diag import target
from selcore import *

FIELDS=['one_pct','two_pct','chance_one_pct','chance_two_pct','stable_correct','stable_wrong',
        'repeat_wrong_classes_ge2','two_with_equal_or_stronger_wrong_pct',
        'two_uncontested_pct','strongest_wrong','same_patch_excess_two_pp',
        'strongest_correct_pct','wrong_ge_two_pct','one_with_equal_or_stronger_wrong_pct']

def hyper(n=49):
    lut=np.zeros((n+1,n+1,2),dtype=float)
    for a in range(n+1):
        for b in range(n+1):
            den=comb(n,b)
            zero=comb(n-a,b)
            one=0 if b==0 else a*comb(n-a,b-1)
            lut[a,b]=[(den-zero)/den,(den-zero-one)/den]
    assert np.allclose(lut,lut.transpose(1,0,2))
    assert lut[n,n,1]==1 and lut[1,1,1]==0
    return lut

def details(a,b,y,nc):
    n,r,p=a.shape
    keep=(a==b)&(a>=0)
    hit=keep&(a==y[:,None,None])
    wrong=keep&~hit
    z=hit.sum(2)
    A=(a==y[:,None,None]).sum(2)
    B=(b==y[:,None,None]).sum(2)
    chance=hyper(p)[A,B]*100
    # Count distinct wrong modes supported at matched positions in both halves.
    hist=np.zeros((n*r,nc+1),dtype=np.int16)
    row=np.arange(n*r)[:,None]
    np.add.at(hist,(row,np.where(wrong,a+1,0).reshape(-1,p)),1)
    W=hist[:,1:].reshape(n,r,nc)
    assert np.array_equal(W.sum(2),wrong.sum(2))
    rival=W.max(2)
    return np.stack([(z>=1)*100,(z>=2)*100,chance[:,:,0],chance[:,:,1],z,wrong.sum(2),
                     (W>=2).sum(2),((z>=2)&(rival>=z))*100,
                     ((z>=2)&(rival<2))*100,rival,(z>=2)*100-chance[:,:,1],
                     (z>rival)*100,(rival>=2)*100,((z>=1)&(rival>=z))*100],2)

def summarize(z,y,h):
    real=z[h,0]
    mix=z[h,1:].mean(1)
    return dict(n=int(h.sum()),real=real.mean(0).round(6).tolist(),mix=mix.mean(0).round(6).tolist(),
        diff95=[interval(r,y[h]) for r in (real-mix).T],over_random=interval(real[:,10],y[h]),
        n1=int((real[:,4]>=1).sum()),n2=int((real[:,4]>=2).sum()),
        opposed=int((real[:,7]>0).sum()),uncontested=int((real[:,8]>0).sum()))

def run(j):
    snapshots=wait_for('cr_classes',j)
    meta=wait_for('cr_grade',j)
    prop=wait_for('cr_propose',j)
    path=f'cr_local{j}.npz'
    assert file_hash(path)==meta['sha']
    fl=f'cr_class_local{j}.npz'
    assert file_hash(fl)==snapshots['sha']
    ref=np.load(fl);d=np.load(path)
    L,Y=target(j)
    y=Y.cpu().numpy()
    assert np.array_equal(y,ref['y']) and np.array_equal(y,d['y'])
    nc=int(L.max())+1
    picks={}
    for name,(ids,k) in panels(len(L)).items():
        if name=='full':continue
        a=read_rank(f'cr_indices_{name}{j}.npy',prop[name]['sha'])
        out=[]
        for i in range(0,len(a),96):
            ix=t.tensor(a[i:i+96],device='cuda',dtype=t.long)
            classes=L[ids][ix].long()
            out.append(leader(summation(classes,nc)).cpu())
        v=t.cat(out).numpy()
        npos=(v==y[:,None,None]).sum(2)
        assert np.array_equal(npos,ref[name][:,:,6])
        picks[name]=v
    z=details(picks['a'],picks['b'],y,nc)
    assert np.array_equal(z,details(picks['b'],picks['a'],y,nc))
    result=dict(fields=FIELDS)
    for name in ['full','a','b']:
        result[name]={k:summarize(z,y,h) for k,h in groups(d[name]).items() if k!='all' or name=='full'}
    save('cr_minority',j,result)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
