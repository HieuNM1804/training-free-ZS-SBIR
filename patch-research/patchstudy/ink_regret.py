"""Post-hoc decomposition of a frozen selection. No new retrieval choices."""
from cr_ballot import wait_for,file_hash
from ce_diag import loadce
from ink_transfer import paired_ci
from selcore import *

def describe(a,fp,s,pick,ink,y):
    row=np.arange(len(y))
    assert np.array_equal(pick,s.argmax(1))
    selected=a[row,pick]
    chosen=ink[row,pick]
    bound=a.max(1)
    within=np.where(ink==chosen[:,None],a,-1).max(1)
    group=bound-within
    position=within-selected
    assert (group>=0).all() and (position>=0).all()
    assert np.allclose(group+position,bound-selected)
    tops=[]
    out=dict(n=len(y),drawn=int(chosen.sum()),selected=float(selected.mean()),
             ceiling=float(bound.mean()),wrong_group=int((group>0).sum()),
             group=paired_ci(group,y),position=paired_ci(position,y),
             total=paired_ci(bound-selected,y))
    for name,mask in [("white",~ink),("ink",ink)]:
        cnt=mask.sum(1)
        choice=np.where(mask,s,-np.inf).argmax(1)
        ap=np.where(cnt>0,a[row,choice],-1)
        tops.append(ap)
        eligible=cnt>=2
        beats=((ap[:,None]>a).astype(float)+.5*(ap[:,None]==a))*mask
        rate=100*(beats[eligible].sum(1)-.5)/(cnt[eligible]-1)
        out[name]=dict(n=int(eligible.sum()),rate=paired_ci(rate,y[eligible]),
                       n_chosen=int(mask[row,pick].sum()),
                       mean_selected=float(selected[mask[row,pick]].mean()))
    oracle=np.maximum(*tops)
    assert (oracle>=selected).all() and (oracle<=bound).all()
    out.update(two=float(oracle.mean()),two_minus_fp=paired_ci(oracle-fp,y),
               two_minus_selected=paired_ci(oracle-selected,y),
               fp=float(fp.mean()),same_group_ceiling=float(within.mean()))
    return out

@t.inference_mode()
def study(j):
    frozen=wait_for("ink_select",j)
    native=wait_for("ink_retrieval",j)
    prop=wait_for("cr_propose",j)
    inc=wait_for("ink_paths",j)
    ref=wait_for("cr_grade",j)
    for f,h in [(f"ip_choices{j}.npz",frozen["sha"]),(f"ip_native{j}.npz",native["sha"]),
                (f"ce_tokens{j}.npy",prop["tokens"]),(f"cr_local{j}.npz",ref["sha"]),
                (f"ink_mass{j}.npy",inc["mass"])]:
        assert file_hash(f)==h
    chosen=np.load(f"ip_choices{j}.npz")
    ink=np.load(f"ink_mass{j}.npy")>0
    labels=np.load(f"ip_native{j}.npz")
    y=labels["y"]
    old=np.load(f"cr_local{j}.npz")
    assert np.array_equal(old["y"],y)
    a=labels["full"][:,1:,0]
    fp=labels["full"][:,0,0]
    V,_=loadce(j)
    near=[]
    for v in V.split(48):
        x=v.cuda()
        near.append((x[:,1:]*x[:,:1]).sum(2).cpu())
    z=np.concatenate((chosen["full_scores"],t.cat(near).numpy()[:,None]),1).astype(float)
    out={}
    for name,h in [("all",y>=0),("miss",(old["full"][:,-2:,2]==0).all(1))]:
        rows={}
        for index,label in enumerate(frozen["methods"][:4]):
            values=describe(a[h],fp[h],z[h,index],chosen["full"][h,index]-1,ink[h],y[h])
            assert abs(values["selected"]-native["full"][name]["ap"][index])<1e-6
            rows[label]=values
        out[name]=rows
    save("ink_regret",j,out)

if __name__=="__main__":
    init()
    for j in "12":study(j)
    print("DONE")
