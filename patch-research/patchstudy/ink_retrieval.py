"""Grade the fixed choices and reference FP. All call sites load selection hashes first."""
from cr_ballot import panels,wait_for,file_hash
from ce_diag import loadce,target
from ink_transfer import choose,paired_ci
from ink_select import METHODS
from selcore import *

def metrics_of_order(order,labels,y,cut,pk):
    hit=(labels[order[...,:cut]]==y[:,None,None]).float()
    cnt=hit.cumsum(-1)
    rank=t.arange(1,cut+1,device=hit.device)
    ap=(hit*cnt/rank).sum(2)*100/cnt[:,:,-1].clamp_min(1)
    return t.stack([ap,cnt[:,:,pk-1]*(100/pk)],2)

def evaluate(x,g,labels,y,j,k):
    # Match the matrix layout of prior AP ceilings and transfer checks.
    rows=[]
    flat=j=="2" and k==100
    step=16 if flat else 24
    cut=len(g) if j=="1" else k
    pk=100 if j=="1" else k
    for v,h in zip(x.split(step),y.split(step)):
        score=(v.flatten(0,1)@g.T).view(len(v),v.size(1),-1) if flat else v@g.T
        order=score.argsort(dim=2,descending=True,stable=True)
        rows.append(metrics_of_order(order,labels,h,cut,pk))
    return t.cat(rows)

def describe(scores,idx,y,h,ink,source):
    row=np.arange(len(idx))
    q=scores[row[:,None],idx]
    # Uniform is the analytical expectation of choosing a patch.
    avg=scores[:,1:].mean(1,keepdims=True)
    vals=np.concatenate((q,avg),1)[h]
    tags=METHODS+["uniform"]
    ap=vals[:,:,0]
    diffs={name:paired_ci(ap[:,0]-ap[:,i],y[h]) for i,name in enumerate(tags) if i}
    patches=scores[:,1:,0]
    positive=h&(patches.max(1)>scores[:,0,0])
    cutoff=np.sort(patches,axis=1)[:,-3]
    top3=(q[:,:-1,0]>=cutoff[:,None])[positive]
    random3=(patches>=cutoff[:,None])[positive].mean(1)
    # Is a winning white position actually found? Ties count if they have maximal AP.
    _,_,blank=choose(source[:,1:,0],ink)
    w=h&blank
    picked=source[row[:,None],idx[:,:-1],0]
    best=source[:,1:,0].max(1)
    won=(picked==best[:,None])[w]
    count=(~ink[row[:,None],idx[:,:-1]-1])[w]
    assert np.all(~won|count)
    return dict(n=int(h.sum()),classes=len(np.unique(y[h])),ap=ap.mean(0).tolist(),
        precision=vals[:,:,1].mean(0).tolist(),diff=diffs,eligible=int(positive.sum()),
        hits3=top3.sum(0).tolist(),uniform3=float(random3.mean()),white_wins=int(w.sum()),
        chose_white=count.sum(0).tolist(),won_white=won.sum(0).tolist(),
        same_as_primary=(idx[h,:-1]==idx[h,:1]).sum(0).tolist())

@t.inference_mode()
def run(j):
    sel=wait_for("ink_select",j)
    enc=wait_for("ink_paths",j)
    prop=wait_for("cr_propose",j)
    fixed=wait_for("cr_grade",j)
    check=wait_for("ink_check",j)
    assert sel["methods"]==METHODS
    for fname,h in [(f"ip_choices{j}.npz",sel["sha"]),(f"ink_mass{j}.npy",enc["mass"]),
                    (f"ce_tokens{j}.npy",prop["tokens"]),(f"photo{j}.npy",prop["photos"]),
                    (f"cr_local{j}.npz",fixed["sha"])]:
        assert file_hash(fname)==h
    V,m=loadce(j)
    z=np.load(f"ip_choices{j}.npz")
    ink=np.load(f"ink_mass{j}.npy")>0
    old=np.load(f"cr_local{j}.npz")
    L,Y=target(j)
    y=Y.cpu().numpy()
    assert np.array_equal(y,old["y"])
    parts=panels(len(m.G))
    memo={}
    for name,(ids,k) in parts.items():
        assert hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()==prop[name]["ids"]
        g=m.G[ids];l=L[ids]
        buf=[]
        for i in range(0,len(V),96):
            sl=slice(i,i+96)
            buf.append(evaluate(V[sl].cuda(),g,l,Y[sl],j,k).cpu())
            if i%4608==0:print("natural AP",j,name,i,flush=True)
        arr=t.cat(buf).numpy().astype(float)
        assert arr.shape==(len(y),50,2) and np.isfinite(arr).all()
        memo[name]=arr
    assert abs(memo["full"][:,1:,0].max(1).mean()-check["all"]["full"]["best"])<.005
    assert abs(memo["full"][:,0,0].mean()-check["all"]["full"]["fp"])<.005
    result=dict(methods=METHODS+["uniform"],selected=sel["sha"])
    fn=Path(f"ip_native{j}.npz")
    assert not fn.exists()
    np.savez_compressed(fn,**memo,y=y)
    result["sha"]=file_hash(fn)
    for name,src,dst in [("full","full","full"),("ab","a","b"),("ba","b","a")]:
        idx=z[src]
        hard=(old[src][:,-2:,2]==0).all(1)
        assert int(hard.sum())==fixed[name]["miss"]["n"]
        result[name]={tag:describe(memo[dst],idx,y,h,ink,memo[src])
                      for tag,h in [("all",y>=0),("miss",hard)]}
        if src=="full":
            # Previous comparator, retrieval using the seed centroid itself.
            qs=[]
            for i in range(0,len(V),128):
                sl=slice(i,i+128)
                _,u=m.choose(V[sl].cuda(),200)
                order=(u@m.H.T).argsort(dim=1,descending=True,stable=True)
                qs.append(metrics_of_order(order[:,None],L,Y[sl],len(L) if j=="1" else 200,
                                           100 if j=="1" else 200).cpu())
            qe=t.cat(qs).numpy()[:,0].astype(float)
            joint=memo["full"][np.arange(len(y)),idx[:,0],0]
            result["qe"]=dict(mean=qe.mean(0).tolist(),diff=paired_ci(joint-qe[:,0],y))
    save("ink_retrieval",j,result)

if __name__=="__main__":
    init()
    for j in "12":run(j)
    print("DONE")
