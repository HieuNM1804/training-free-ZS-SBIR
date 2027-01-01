"""Explain the observed class counts by ink support; no new retrieval scores."""
from cr_classes import leader,summation
from cr_grade import groups,read_rank,interval
from cr_ballot import file_hash,wait_for
from allpatch import Images,paths,data
from selcore import *

def by_mask(x,labels,white,nc):
    # The full total per class equals WW + WI + II, excluding same photos.
    b,r,p,k=x.shape
    z=x.reshape(b*r,p,k)
    W=white.repeat_interleave(r,0)
    I=~W
    c=summation(labels[z].long(),nc)
    bins=labels.long().expand(b*r,-1)
    def counts(mask):
        votes=(c*mask[:,:,None]).sum(1)
        ss=(c.square()*mask[:,:,None]).sum(1)
        u=mask[:,:,None].expand(-1,-1,k).reshape(b*r,-1).long()
        v=summation(z.flatten(1),len(labels),u)
        shared=summation(bins,nc,v*(v-1)//2)
        return (votes.square()-ss)//2-shared
    full=counts(t.ones_like(W))
    ww=counts(W)
    ii=counts(I)
    wi=full-ww-ii
    assert (ww>=0).all() and (wi>=0).all() and (ii>=0).all()
    return t.stack([ww,wi,ii],2).reshape(b,r,nc,3)

def analyze(z,y,w,hard,leading):
    n,r,c,p=z.shape
    totals=z.sum(3)
    valid=(totals==totals.max(2,keepdims=True)).sum(2)==1
    pred=np.where(valid,totals.argmax(2),-1)
    assert np.array_equal(pred,leading)
    row=np.arange(n)
    wrong=hard&(pred[:,0]>=0)&(pred[:,0]!=y)
    base=100*(1-(49-w)*(48-w)/(49*48))
    winner=pred[:,0]
    assert wrong.sum()>0
    R=z[row,:,winner]
    T=z[row,:,y]
    assert np.all(R[wrong,0].sum(1)>T[wrong,0].sum(1))
    def part(v,h):
        # Same sketches, same class, same positions for the matched rotations.
        h=h&(v[:,:,0:3].sum(2)>0).all(1)
        frac=100*v[h]/v[h].sum(2,keepdims=True)
        has=frac[:,:,:2].sum(2)
        return dict(n=int(h.sum()),base=float(base[h].mean()),
              share=frac[:,0].mean(0).tolist(),mix=frac[:,1:].mean((0,1)).tolist(),
              vs_count=interval(has[:,0]-base[h],y[h]),
              vs_mix=interval(has[:,0]-has[:,1:].mean(1),y[h]))
    def actual(v,h):
        h=h&(v[:,0].sum(1)>0)
        frac=100*v[h,0]/v[h,0].sum(1,keepdims=True)
        return dict(n=int(h.sum()),base=float(base[h].mean()),
              share=frac.mean(0).tolist(),vs_count=interval(frac[:,:2].sum(1)-base[h],y[h]))
    gap=R[wrong,0]-T[wrong,0]
    total=gap.sum(1)
    # Only ratios of aggregate counts for the signed gap, robust to very small margins.
    return dict(n=int(hard.sum()),wrong=int(wrong.sum()),winning=actual(R,wrong),truth=actual(T,wrong),
           matched_winning=part(R,wrong),matched_truth=part(T,wrong),
           gap_counts=gap.sum(0).tolist(),gap_share=(100*gap.sum(0)/total.sum()).tolist(),
           same_ink_more=int((gap[:,2]>0).sum()),same_ink_equal=int((gap[:,2]==0).sum()),
           same_ink_less=int((gap[:,2]<0).sum()))

@t.inference_mode()
def run(j):
    prop=wait_for('cr_propose',j)
    blank=wait_for('cr_blank',j)
    cl=wait_for('cr_classes',j)
    grade=wait_for('cr_grade',j)
    assert file_hash(f'cr_class_local{j}.npz')==cl['sha']
    assert file_hash(f'cr_local{j}.npz')==grade['sha']
    ref=np.load(f'cr_class_local{j}.npz')
    ev=np.load(f'cr_local{j}.npz')
    names,_,L,q,Y=paths('sketchy_'+j)
    y=Y.numpy()
    assert np.array_equal(y,ref['y']) and np.array_equal(y,ev['y'])
    raw=read_rank(f'cr_indices_full{j}.npy',prop['full']['sha'])
    pieces=[];white=[];n=0;sha=hashlib.sha256()
    gl=L.cuda()
    for rgb in data.threaded_batches(Images(q),96,5,True):
        sha.update(memoryview(rgb.numpy()).cast('B'))
        x=rgb.view(len(rgb),7,32,7,32,3)
        W=(x==255).all(dim=(2,4,5)).reshape(len(rgb),49)
        sl=slice(n,n+len(rgb))
        ix=t.tensor(raw[sl],device='cuda',dtype=t.long)
        z=by_mask(ix,gl,W.cuda(),len(names))
        n+=len(rgb)
        pieces.append(z.cpu())
        white.append(W.sum(1))
    assert n==len(y) and sha.hexdigest()==blank['rgb']
    counts=t.cat(pieces).numpy()
    nwhite=t.cat(white).numpy()
    idx=np.arange(n)
    a=counts[idx,:,y].sum(2)
    b=counts.sum((2,3))-a
    assert np.allclose(np.stack([a,b],2)*100/(1176*200**2),ref['full'][:,:,2:4],atol=1e-5)
    out=dict(columns=['white_white','white_ink','ink_ink'])
    for group,h in groups(ev['full']).items():
        assert nwhite[h].sum()==blank['full'][group]['white'][0]
        m=analyze(counts,y,nwhite,h,ref['full'][:,:,4])
        assert m['wrong']==blank['full'][group]['wrong']
        out[group]=m
    save('cr_partition',j,out)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
