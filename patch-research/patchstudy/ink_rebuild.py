"""Reconstruct label-free choices and evaluation matrices in a new Colab session."""
from ink_restore import archived
from ink_retrieval import evaluate
import ink_select
from cr_ballot import panels,file_hash,wait_for
from ce_diag import loadce,target
from selcore import *

@t.inference_mode()
def rebuild(j):
    restored=wait_for("ink_restore",j)
    prior=archived("ink_paths",j)
    assert all(restored[k]==prior[k] for k in ("n","rgb","mass","tokens","sha"))
    pr=archived("cr_propose",j)
    assert file_hash(f"photo{j}.npy")==pr["photos"]
    # Only the dependency lookup changes. The selection function hashes its actual arrays.
    ink_select.wait_for=archived
    ink_select.run(j)
    selected=json.loads(Path(f"ink_select_{j}.json").read_text())
    assert selected==archived("ink_select",j)
    print("all indices and scores match",j,flush=True)
    V,m=loadce(j)
    L,Y=target(j)
    memo={}
    for name,(ids,k) in panels(len(L)).items():
        assert hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()==pr[name]["ids"]
        g,lab=m.G[ids],L[ids]
        buf=[]
        for i in range(0,len(V),96):
            sl=slice(i,i+96)
            buf.append(evaluate(V[sl].cuda(),g,lab,Y[sl],j,k).cpu())
            if i%4608==0:print("AP replay",j,name,i,flush=True)
        memo[name]=t.cat(buf).numpy().astype(float)
    f=Path(f"ip_native{j}.npz")
    assert not f.exists()
    np.savez_compressed(f,**memo,y=Y.cpu().numpy())
    actual=file_hash(f)
    assert actual==archived("ink_retrieval",j)["sha"],actual
    save("ink_rebuild",j,dict(n=len(V),choices=selected["sha"],native=actual,
                              vectors=restored["sha"],photos=pr["photos"]))

if __name__=="__main__":
    init()
    for j in "21":rebuild(j)
    print("DONE")
