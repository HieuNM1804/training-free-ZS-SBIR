"""Post-hoc selection audit, all positions and the frozen label-free choices only."""
from cr_ballot import wait_for,file_hash
from ink_retrieval import evaluate
from ink_transfer import paired_ci
from ce_diag import loadce,target
from selcore import *

def describe(values,y):
    assert np.isfinite(values).all() and len(values)==len(y)
    result=dict(n=len(y),classes=len(np.unique(y)))
    for a,name in enumerate(("ap","precision","margin")):
        b,c,p,f=values[:,:,a].T
        result[name]=dict(means=values[:,:,a].mean(0).tolist(),cls=paired_ci(f-p,y),
                peers=paired_ci(f-c,y),cls_only=paired_ci(c-b,y),peers_only=paired_ci(p-b,y),
                interaction=paired_ci(f-p-c+b,y))
    return result

def group_mean(v,mask):
    return (v*mask[:,:,None,None]).sum(1)/mask.sum(1)[:,None,None]

@t.inference_mode()
def run(j):
    enc=wait_for("ink_paths",j)
    sel=wait_for("ink_select",j)
    old=wait_for("ink_retrieval",j)
    src=wait_for("cr_propose",j)
    for file,h in [(f"ip_vectors{j}.npy",enc["sha"]),(f"ink_mass{j}.npy",enc["mass"]),
                   (f"ip_choices{j}.npz",sel["sha"]),(f"ip_native{j}.npz",old["sha"]),
                   (f"ce_tokens{j}.npy",src["tokens"]),(f"photo{j}.npy",src["photos"])]:
        assert file_hash(file)==h
    z=np.load(f"ip_vectors{j}.npy",mmap_mode="r")
    ink=np.load(f"ink_mass{j}.npy")>0
    idx=np.load(f"ip_choices{j}.npz")["full"]
    cache=np.load(f"ip_native{j}.npz")
    native=cache["full"][:,1:]
    v,m=loadce(j)
    mask=ink.any(1)&(~ink).any(1)
    cols={name:idx[:,i]-1 for i,name in enumerate(sel["methods"]) if name in ("joint","near","previous")}
    assert mask.any() and all((c>=0).all() for c in cols.values())
    L,Y=target(j)
    y=Y.cpu().numpy()
    assert np.array_equal(cache["y"],y)
    labels=t.arange(int(L.max())+1,device=L.device)[:,None]
    hit=(L[None]==labels).double()
    means=(hit/hit.sum(1,keepdim=True)-(1-hit)/(1-hit).sum(1,keepdim=True))@m.G.double()
    blocks=[]
    for i in range(0,len(y),96):
        sl=slice(i,i+96)
        data=t.tensor(z[sl],device="cuda")
        x=v[sl,1:].cuda()
        # Report both ranked performance and a linear functional of normalized outputs.
        values=[evaluate(w,m.G,L,Y[sl],j,200).double() for w in data.unbind(1)]
        values.append(t.tensor(native[sl],device="cuda"))
        vec=t.cat((data,x[:,None]),1).double()
        margin=100*(vec*means[Y[sl],None,None]).sum(3)
        joined=t.cat((t.stack(values,1),margin.unsqueeze(-1)),3)
        blocks.append(joined.transpose(1,2).cpu())
        if i%3072==0:print("group audit",j,i,len(y),flush=True)
    all_=t.cat(blocks).numpy()
    assert all_.shape==(len(y),49,4,3)
    white=group_mean(all_[mask],~ink[mask])
    drawn=group_mean(all_[mask],ink[mask])
    out=dict(conditions=["B","C","P","F"],white=describe(white,y[mask]),
             drawn=describe(drawn,y[mask]),white_minus_drawn=describe(white-drawn,y[mask]))
    rows=np.arange(len(y))
    for name,col in cols.items():
        yes=ink[rows,col]
        vals=all_[rows,col]
        z0=describe(vals,y)
        assert abs(z0["ap"]["means"][3]-old["full"]["all"]["ap"][sel["methods"].index(name)])<1e-5
        d=dict(all=z0)
        for field,keep in [("white",~yes),("drawn",yes)]:
            if keep.any():d[field]=describe(vals[keep],y[keep])
        out[name]=d
    save("ink_bias",j,out)

if __name__=="__main__":
    init()
    for j in "12":run(j)
    print("DONE")
