"""Freeze one selection rule and its controls for the full and both half galleries."""
from cr_ballot import wait_for,panels,file_hash
from ce_diag import loadce
from selindex import Index
from selcore import *

METHODS=["joint","raw","shift","near","previous","fp"]

def rotate_group(ink):
    # Match P_i to the next C in cyclic patch index order within the same ink status.
    n,p=ink.shape
    row=t.arange(n,device=ink.device)[:,None]
    col=t.arange(p,device=ink.device).expand(n,p)
    perm=t.where(ink,col,col+p).argsort(1)
    size=ink.long().sum(1,keepdim=True)
    step=t.where(col+1==size,0,col+1)
    step=t.where((col==p-1)&(size!=p),size,step)
    out=t.empty_like(col).scatter_(1,perm,perm[row,step])
    return out

def top(g,x,k):
    # Ties internal to top k do not change set membership. Resolve boundary ties only.
    s=x.flatten(0,1)@g.T
    v,i=s.topk(k+1,dim=1,sorted=True)
    edge=v[:,k-1]==v[:,k]
    # A tied item enters if its index is among the earliest remaining slots.
    where=t.nonzero(edge,as_tuple=True)[0]
    if len(where):
        i[where,:k]=s[where].argsort(dim=1,descending=True,stable=True)[:,:k]
    return i[:,:k].reshape(len(x),49,k),len(where)

def counts(b,c,p,rotate,num):
    n,d,k=b.shape
    # Use one row per receiver and three bit masks in a single byte.
    R=t.zeros((n,d,num),dtype=t.uint8,device=b.device)
    R.scatter_(2,b,1)
    seen=R.gather(2,c).bool()
    R.scatter_(2,c,(~seen).byte()*2+seen.byte()*3)
    val=R.gather(2,p)
    raw=(val>=2).sum(2)
    joint=(val==2).sum(2)
    row=t.arange(n,device=b.device)[:,None,None]
    shift=((val.bitwise_and(1)==0)&(R[row,rotate[:,:,None],p]==2)).sum(2)
    return t.stack([joint,raw,shift],1)

def select(idx,x,paths,ink,k):
    rotate=rotate_group(ink)
    B,C,P=[top(idx.G,u,k) for u in paths.unbind(1)]
    scores=counts(B[0],C[0],P[0],rotate,len(idx.G))
    near=(x[:,1:]*x[:,:1]).sum(2).argmax(1)+1
    old=idx.choose(x,k)[0]
    choices=t.cat([scores.argmax(2)+1,near[:,None],old[:,None],t.zeros_like(old[:,None])],1)
    return choices,scores,rotate,[B[1],C[1],P[1]]

def summary(choices,scores,ink,k):
    best=scores.max(2)
    same=(scores==best[:,:,None]).sum(2)
    assert (scores[:,0]<=scores[:,1]).all() and scores.min()>=0 and scores.max()<=k
    assert (choices[:,:3]==scores.argmax(2)+1).all()
    assert (choices[:,-1]==0).all() and choices[:,:-1].min()>=1 and choices.max()<=49
    return dict(k=k,zero=(best==0).sum(0).tolist(),ties=(same>1).sum(0).tolist(),
                best_pct=(best.mean(0)*100/k).tolist(),
                drawn=ink[np.arange(len(ink))[:,None],choices[:,:-1]-1].sum(0).tolist())

@t.inference_mode()
def run(j):
    enc=wait_for("ink_paths",j)
    src=wait_for("cr_propose",j)
    for f,h in [(f"ip_vectors{j}.npy",enc["sha"]),(f"ink_mass{j}.npy",enc["mass"]),
                (f"ce_tokens{j}.npy",enc["tokens"]),(f"photo{j}.npy",src["photos"])]:
        assert file_hash(f)==h
    V,m=loadce(j)
    Z=np.load(f"ip_vectors{j}.npy",mmap_mode="r")
    ink=np.load(f"ink_mass{j}.npy")>0
    n=len(V)
    parts=panels(len(m.G))
    banks={name:Index(m.G[ix]) for name,(ix,k) in parts.items()}
    meta=dict(n=n,methods=METHODS,paths=enc["sha"])
    result={}
    for name,(ids,k) in parts.items():
        assert hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()==src[name]["ids"]
        choices=[];scores=[];edges=np.zeros(3,int)
        for i in range(0,n,48):
            sl=slice(i,i+48)
            idx,q,_,tied=select(banks[name],V[sl].cuda(),t.tensor(Z[sl],device="cuda"),
                              t.tensor(ink[sl],device="cuda"),k)
            choices.append(idx.cpu())
            scores.append(q.cpu())
            edges+=tied
            if i%3072==0:print("sets",j,name,i,n,flush=True)
        chosen=t.cat(choices).numpy()
        values=t.cat(scores).numpy()
        result[name]=chosen
        result[name+"_scores"]=values.astype(np.int16)
        meta[name]=summary(chosen,values,ink,k)
        meta[name]["boundary"]=edges.tolist()
    fname=Path(f"ip_choices{j}.npz")
    assert not fname.exists()
    np.savez_compressed(fname,**result)
    meta["sha"]=file_hash(fname)
    save("ink_select",j,meta)

if __name__=="__main__":
    init()
    for j in "12":run(j)
    print("DONE")
