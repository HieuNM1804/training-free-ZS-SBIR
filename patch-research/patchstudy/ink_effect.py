"""Paired AP at the same position. Only oracle analysis uses source labels."""
from ink_retrieval import evaluate
from ink_transfer import choose,paired_ci
from cr_ballot import panels,wait_for,file_hash
from ce_diag import loadce,target
from selcore import *

CONDITIONS=["B","C","P","F"]
EFFECTS=["F-P","F-C","C-B","P-B","interaction","F-B"]

def effects(a,y):
    b,c,p,f=a[:,:,0].T
    cols=(f-p,f-c,c-b,p-b,f-c-p+b,f-b)
    return dict(n=len(y),classes=len(np.unique(y)),ap=a[:,:,0].mean(0).tolist(),
                precision=a[:,:,1].mean(0).tolist(),
                effects={name:paired_ci(d,y) for name,d in zip(EFFECTS,cols)},
                up=[int((d>0).sum()) for d in cols],down=[int((d<0).sum()) for d in cols])

def describe(data,mask,y,other):
    selected=data[mask]
    info=effects(selected,y[mask])
    f=selected[:,3,0];delta=selected[:,2,0]-selected[:,1,0]
    info["peer_minus_cls"]=paired_ci(delta,y[mask])
    info["f_over_other"]=paired_ci(f-other[mask,3,0],y[mask])
    return info

@t.inference_mode()
def run(j):
    rp=wait_for("ink_retrieval",j)
    enc=wait_for("ink_paths",j)
    src=wait_for("cr_propose",j)
    prev=wait_for("cr_grade",j)
    old=wait_for("ink_transfer",j)
    for fn,h in [(f"ip_native{j}.npz",rp["sha"]),(f"ip_vectors{j}.npy",enc["sha"]),
                 (f"ink_mass{j}.npy",enc["mass"]),(f"cr_local{j}.npz",prev["sha"]),
                 (f"ce_tokens{j}.npy",src["tokens"]),(f"photo{j}.npy",src["photos"])]:
        assert file_hash(fn)==h
    scores=np.load(f"ip_native{j}.npz")
    original=np.load(f"cr_local{j}.npz")
    paths=np.load(f"ip_vectors{j}.npy",mmap_mode="r")
    ink=np.load(f"ink_mass{j}.npy")>0
    V,m=loadce(j)
    L,Y=target(j)
    y=Y.cpu().numpy()
    assert np.array_equal(y,scores["y"]) and np.array_equal(y,original["y"])
    panels_=panels(len(L))
    out=dict(conditions=CONDITIONS,effect_order=EFFECTS,source_ap=rp["sha"])
    cache={}
    for a,b in [("a","b"),("b","a")]:
        rows=np.arange(len(y))
        left=scores[a][:,1:]
        right=scores[b][:,1:]
        winner,draw,white=choose(left[:,:,0],ink)
        pos=np.column_stack((winner,draw))
        h=(original[a][:,-2:,2]==0).all(1)
        selected=rows[white]
        ids,k=panels_[b]
        g=m.G[ids]
        labs=L[ids]
        vals=[]
        # Each chosen white token and its best alternative with ink. No reselection.
        for start in range(0,len(selected),128):
            ix=selected[start:start+128]
            w=pos[ix]
            sub=paths[ix[:,None],:,w,:]
            assert sub.shape==(len(ix),2,3,512)
            q=t.tensor(sub.reshape(len(ix),6,512),device="cuda")
            z=evaluate(q,g,labs,Y[ix],j,k)
            vals.append(z.reshape(len(ix),2,3,2).cpu())
        arr=t.cat(vals).numpy().astype(float)
        real=right[selected[:,None],pos[selected]]
        data=np.concatenate([arr,real[:,:,None,:]],2)
        assert np.isfinite(data).all()
        cache[a+b+"_rows"]=selected
        cache[a+b+"_positions"]=pos[selected]
        cache[a+b+"_scores"]=data
        cache[a+b+"_hard"]=h[selected]
        A,B=data[:,0],data[:,1]
        result={}
        for tag,mask in [("all",white[selected]),("source",h[selected])]:
            ref=old[a+b]["primary"][tag]
            subset=white if tag=="all" else white&h
            assert int(mask.sum())==ref["white"]==int(subset.sum())
            r=dict(white=describe(A,mask,y[selected],B),drawn=describe(B,mask,y[selected],A))
            for name,field in [("white","subset_any"),("drawn","subset_ink")]:
                assert abs(r[name]["ap"][3]-ref[field])<.005
            for name,d in (("cls",A[:,3,0]-A[:,2,0]-B[:,3,0]+B[:,2,0]),
                           ("peers",A[:,3,0]-A[:,1,0]-B[:,3,0]+B[:,1,0])):
                r["difference_"+name]=paired_ci(d[mask],y[selected][mask])
            result[tag]=r
        out[a+b]=result
        print("measured",j,a+b,len(selected),flush=True)
    file=Path(f"ip_effect{j}.npz")
    assert not file.exists()
    np.savez_compressed(file,**cache)
    out["sha"]=file_hash(file)
    save("ink_effect",j,out)

if __name__=="__main__":
    init()
    for j in "12":run(j)
    print("DONE")
