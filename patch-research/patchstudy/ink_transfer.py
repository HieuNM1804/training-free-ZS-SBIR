"""Label-assisted diagnostic only. Evaluate frozen source winners on other photos."""
from cr_ballot import panels,wait_for,file_hash
from ce_diag import loadce,target
from selcore import *
from ce_moments import grade as full_grade

def grade(v,g,gl,y,j):
    if j=='1':
        return full_grade(v,g,gl,y,j)
    parts=[]
    for x,z in zip(v.split(16),y.split(16)):
        n=len(x)
        ix=(x.flatten(0,1)@g.T).argsort(dim=1,descending=True,stable=True)[:,:100]
        h=(gl[ix]==z.repeat_interleave(50)[:,None]).float()
        c=h.cumsum(-1)
        ar=t.arange(1,101,device=g.device)
        parts.append(((h*c/ar).sum(1)*100/c[:,-1].clamp_min(1)).view(n,50))
    return t.cat(parts)

def paired_ci(x,y):
    return np.round(ci(x,np.unique(y,return_inverse=True)[1])[:3],5).tolist()

def choose(a,ink):
    inside=np.where(ink,a,-np.inf).argmax(1)
    best=a.argmax(1)
    rows=np.arange(len(inside))
    wins=a[rows,best]>a[rows,inside]
    winner=np.where(wins,best,inside)
    assert np.array_equal(wins,~ink[rows,winner])
    assert np.array_equal(a[rows,winner],a.max(1))
    return winner,inside,wins

def profile(s,tgt,ink,y,mask):
    s,tgt,ink,y=(z[mask] for z in (s,tgt,ink,y))
    src,dst=s[:,1:],tgt[:,1:]
    row=np.arange(len(y))
    every,draw,white=choose(src,ink)
    _,_,own=choose(dst,ink)
    a,b=dst[row,every],dst[row,draw]
    delta=a-b
    assert not np.any(delta[~white]) and white.any()
    d=delta[white]
    src_delta=src[row,every]-src[row,draw]
    # Reproduce the archived oracle allowing FP, with its original tie order.
    old=tgt[row,s.argmax(1)]
    return dict(n=len(y),classes=len(np.unique(y)),white=int(white.sum()),target_white=int(own.sum()),
                overlap=int((own&white).sum()),source_gap=paired_ci(src_delta,y),
                fp=float(tgt[:,0].mean()),old=float(old.mean()),any=float(a.mean()),ink=float(b.mean()),
                gap=paired_ci(delta,y),subset_any=float(a[white].mean()),subset_ink=float(b[white].mean()),
                subset_gap=paired_ci(d,y[white]),wins_ties_losses=[int(k.sum()) for k in (d>0,d==0,d<0)])

@t.inference_mode()
def experiment(j):
    previous=wait_for('ink_check',j)
    scores=wait_for('ink_scores',j)
    prop=wait_for('cr_propose',j)
    met=wait_for('cr_grade',j)
    copies=wait_for('cr_copies',j)
    for fname,h in [(f'ink_frozen{j}.npz',scores['frozen']),(f'cr_local{j}.npz',met['sha']),
                    (f'photo{j}.npy',prop['photos']),(f'ce_tokens{j}.npy',prop['tokens'])]:
        assert h==file_hash(fname)
    V,m=loadce(j)
    L,Y=target(j)
    ink=np.load(f'ink_frozen{j}.npz')['values'][:,3]>0
    assert ink.any(1).all()
    z=np.load(f'cr_local{j}.npz')
    y=Y.cpu().numpy()
    assert np.array_equal(y,z['y'])
    def hard(k):return (z[k][:,-2:,2]==0).all(1)
    fix=hard('full')
    assert int(fix.sum())==previous['miss']['full']['n']
    bank=panels(len(L))
    hashes=[hashlib.sha256(x.tobytes()).digest() for x in m.G.cpu().numpy()]
    memo={}
    for name,other in [('a','b'),('b','a')]:
        ids=bank[name][0]
        assert hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()==prop[name]['ids']
        src={hashes[k] for k in bank[other][0]}
        clean=np.array([hashes[k] not in src for k in ids])
        assert int((~clean).sum())==copies[other+name]['excluded']
        for suffix,ix in [('',ids),('_distinct',ids[clean])]:
            gallery,lab=m.G[ix],L[ix]
            buf=[]
            for i in range(0,len(V),96):
                block=slice(i,i+96)
                a=grade(V[block].cuda(),gallery,lab,Y[block],j)
                buf.append(a.cpu())
                if i%4608==0:print('AP',j,name+suffix,i,flush=True)
            a=t.cat(buf).numpy().astype(float)
            assert np.isfinite(a).all() and a.shape==(len(y),50)
            memo[name+suffix]=a
    out={}
    for k,u in [('a','b'),('b','a')]:
        masks=dict(all=np.ones(len(y),dtype=bool),source=hard(k),fixed=fix)
        part={}
        for tag,side in [('primary',u),('distinct',u+'_distinct')]:
            part[tag]={name:profile(memo[k],memo[side],ink,y,mask) for name,mask in masks.items()}
        part['excluded']=copies[k+u]['excluded']
        out[k+u]=part
    save('ink_transfer',j,out)

if __name__=='__main__':
    init()
    for j in '12':experiment(j)
    print('DONE')
