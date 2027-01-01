"""All class labels enter here, after every ranking has been snapshotted."""
from cr_ballot import *
from ce_diag import target
from ce_rivals import grade_order

GRADE = RULES + ['qg','drop']
METRICS = ['ap','p_split','p_k','added_pp','lost_pp','leader','hit']
COMP = ['real','mix','raw','raw_mix','fp','qg','drop']

def read_rank(path,sha):
    assert file_hash(path)==sha,path
    return np.load(path,mmap_mode='r')

def leader(count):
    best=count.amax(-1,keepdim=True)
    ties=(count==best).sum(-1)>1
    return count.argmax(-1).masked_fill(ties,-1)

def score_batch(order,L,y,j,k,nc):
    n,r,g=order.shape
    assert r==len(GRADE)
    qg=order[:,-2,:k]
    inside=t.zeros(n,g,dtype=t.bool,device=order.device).scatter_(1,qg,True)
    relevant=L[None,:]==y[:,None]
    base=(inside&relevant).sum(1)
    rows=[]
    for a in order.unbind(1):
        top=a[:,:k]
        hit=relevant.gather(1,top)
        same=inside.gather(1,top)
        added=(hit&~same).sum(1)
        lost=base-(same&hit).sum(1)
        assert (hit.sum(1)==base+added-lost).all() and (lost>=0).all()
        labels=L[top].long()
        count=t.zeros((n,nc),device=a.device,dtype=t.int32)
        count.scatter_add_(1,labels,t.ones_like(labels,dtype=t.int32))
        stats=grade_order(a,L,y,j,k)
        if k==100:stats[:,1]=stats[:,2]
        extra=t.stack([added*(100/k),lost*(100/k),leader(count),hit.any(1)],1)
        rows.append(t.cat([stats,extra],1))
    out=t.stack(rows,1)
    assert (out[:,:,2]-out[:,-2:-1,2]-out[:,:,3]+out[:,:,4]).abs().max()<2e-5
    return out.cpu()

def evaluate(path,sha,qg,L,Y,j,k):
    order=read_rank(path,sha)
    assert order.shape==(len(Y),len(RULES),len(L)) and len(qg)==len(Y)
    nclass=int(L.max())+1
    blocks=[]
    for i in range(0,len(Y),128):
        sl=slice(i,i+128)
        a=t.tensor(order[sl],device='cuda',dtype=t.long)
        z=t.tensor(qg[sl],device='cuda',dtype=t.long)
        if i==0:
            assert (a.sort(dim=-1).values==t.arange(len(L),device=a.device)).all()
            assert (z.sort(dim=-1).values==t.arange(len(L),device=a.device)).all()
        blocks.append(score_batch(t.cat([a,z],1),L,Y[sl],j,k,nclass))
    return t.cat(blocks).numpy().astype(float)

def groups(scores):
    p=scores[:,:,2]
    empty=p[:,-2]==0
    return dict(all=empty|~empty,miss=empty&(p[:,-1]==0),both=empty&(p[:,8]==0))

def collapse(x):
    return np.stack([x[:,0],x[:,1:4].mean(1),x[:,4],x[:,5:8].mean(1),*x[:,8:].transpose(1,0,2)],1)

def interval(d,y):
    _,g=np.unique(y,return_inverse=True)
    return np.round(ci(d,g)[:3],5).tolist()

def profile(scores,mask,y,k):
    assert mask.sum()>0
    values=scores[mask].copy()
    labels=y[mask]
    # Convert class ids to correctness before combining seeds.
    values[:,:,5]=(values[:,:,5]==labels[:,None])*100
    values[:,:,6]*=100
    z=collapse(values)
    d=z[:,:,3]
    def contrast(p,real=0,mixed=1):
        return [interval(p[:,real]-p[:,j],labels) for j in (mixed,4)]
    return dict(n=len(z),classes=len(np.unique(labels)),means=z.mean(0).round(5).tolist(),
          vs_mix_fp=contrast(d),raw_vs_mix_fp=contrast(d,2,3),
          ap_vs_mix_fp=contrast(z[:,:,0]),
          ap_vs_qg=interval(z[:,0,0]-z[:,5,0],labels),
          signed_counts=[int((z[:,0,c]>0).sum()) for c in (3,4)],
          hit_sum=[int(np.rint(z[:,0,c].sum()*k/100)) for c in (3,4)])

def score(j):
    props=wait_for('cr_ballot',j)
    base=wait_for('cr_qgrank',j)
    assert props['rules']==RULES
    L,Y=target(j)
    y=Y.cpu().numpy()
    keys=panels(len(L))
    data={}
    for key,(ids,k) in keys.items():
        qg=read_rank(f'cr_qg_{key}{j}.npy',base[key])
        data[key]=evaluate(f'cr_order_{key}{j}.npy',props[key]['sha'],qg,L[ids],Y,j,k)
        if key!='full':
            src='b' if key=='a' else 'a'
            data[src+key]=evaluate(f'cr_out_{src}{j}.npy',props[src]['held'],qg,L[ids],Y,j,k)
            assert np.array_equal(data[src+key][:,-2:],data[key][:,-2:])
        print('graded',j,key,flush=True)
    for name,ap in [('fp',69.15898 if j=='1' else 64.69151),('qg',84.04670 if j=='1' else 77.65471)]:
        err=abs(data['full'][:,GRADE.index(name),0].mean()-ap)
        assert err<.005,(name,err)
    assert int(groups(data['full'])['miss'].sum())=={'1':1228,'2':1437}[j]
    path=f'cr_local{j}.npz'
    np.savez_compressed(path,y=y,**data)
    out=dict(methods=COMP,columns=METRICS,sha=file_hash(path))
    for name,src,dst in [('full','full','full'),('ab','a','b'),('ba','b','a')]:
        summary={}
        for group,mask in groups(data[src]).items():
            summary[group]=profile(data[dst],mask,y,keys[dst][1])
            if name!='full':summary[group+'_centers']=profile(data[name],mask,y,keys[dst][1])
        out[name]=summary
    save('cr_grade',j,out)

if __name__=='__main__':
    init()
    for j in '12':score(j)
    print('DONE')
