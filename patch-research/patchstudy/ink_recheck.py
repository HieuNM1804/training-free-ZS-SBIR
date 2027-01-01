"""Independent set counts on real rankings, full primary KD-SBIR evaluation, receiver checks."""
from cr_ballot import panels,wait_for,file_hash
from ce_diag import loadce,target
from tf_sbir import metrics
from selcore import *

def independent_sets(z,g,k,chosen,stored,ink):
    # Repeat actual GEMM batch layout, then stable sort on CPU and count using Python sets.
    starts=np.unique((np.linspace(0,len(z)-1,17).astype(int)//48)*48)
    checked=0
    for i in starts:
        block=t.tensor(z[i:i+48],device="cuda")
        lists=[]
        for u in block.unbind(1):
            scores=(u.flatten(0,1)@g.T)[:49].cpu().numpy()
            lists.append([set(v.tolist()) for v in np.argsort(-scores,axis=1,kind="stable")[:,:k]])
        B,C,P=lists
        for pos in range(49):
            same=np.flatnonzero(ink[i]==ink[i,pos]).tolist()
            nxt=same[(same.index(pos)+1)%len(same)]
            row=[len((C[pos]&P[pos])-B[pos]),len(C[pos]&P[pos]),len((P[pos]-B[pos])&(C[nxt]-B[nxt]))]
            assert row==stored[i,:,pos].tolist(),(i,pos,row,stored[i,:,pos])
            checked+=len(row)
    assert np.array_equal(chosen[:,:3],stored.argmax(2)+1)
    return checked

def eval_kd(order,y,gl,j,half=False):
    order=order.cpu()
    s=t.empty(order.shape,dtype=t.float32)
    s.scatter_(1,order,t.linspace(.9,-.9,len(gl)).expand_as(order))
    k=100 if half else 200
    return metrics.evaluate_batch(list(zip(s,y)),gl,0 if j=="1" else k,100 if j=="1" else k).numpy()*100

def selected_scan(v,g,indices,ref,y,gl,j):
    kd=[];cos=[];diff=[]
    for i in range(0,len(v),96):
        sl=slice(i,i+96)
        rows=np.arange(i,min(i+96,len(v)))
        p=indices[sl,0]
        target=ref[rows,p]
        # Recreate the same full rankings computed for every token, select just the requested one.
        x=v[sl].cuda()
        score=t.cat([(u@g.T)[t.arange(len(u),device="cuda"),t.tensor(pp,device="cuda")]
                     for u,pp in zip(x.split(24),np.array_split(p,np.arange(24,len(p),24)))])
        order=score.argsort(dim=1,descending=True,stable=True)
        result=eval_kd(order,y[sl],gl,j)
        kd.append(result)
        diff.append(np.abs(result-target))
        if i%960==0:
            # Additional check of the actual cosine evaluator, including its tie behavior.
            raw=metrics.evaluate_batch(list(zip(score.cpu(),y[sl])),gl,0 if j=="1" else 200,
                                       100 if j=="1" else 200).numpy()*100
            cos.append(np.abs(raw-target))
        if i%4608==0:print("KD",j,i,flush=True)
    a=np.concatenate(kd).astype(float)
    b=np.concatenate(diff)
    c=np.concatenate(cos)
    assert b.max()<.001,b.max()
    return dict(n=len(a),ap_precision=a.mean(0).tolist(),max_err=b.max(0).tolist(),
                sample=len(c),cos_mean_abs=c.mean(0).tolist(),cos_max=c.max(0).tolist())

def interventional_check(j,e,features,observed,y,gl,m):
    result={}
    for key,dst in [("ab","b"),("ba","a")]:
        ix=panels(len(gl))[dst][0]
        g=m.G[ix]
        rows=e[key+"_rows"]
        positions=e[key+"_positions"]
        indices=np.linspace(0,len(rows)-1,24).astype(int)
        h=rows[indices]
        p=positions[indices]
        tok=features[h[:,None],:,p,:]
        z=t.tensor(tok,device="cuda").view(-1,512)
        order=(z@g.T).argsort(dim=1,descending=True,stable=True)
        kd=eval_kd(order,y[h].repeat_interleave(6),gl[ix],j,True)
        target=e[key+"_scores"][indices,:,:3].reshape(-1,2)
        errors=np.abs(kd-target)
        allsrc=observed[key[0]][:,1:,0]
        ink=observed["ink"]
        # Recover white winners without using the original choice function.
        w=np.where(ink,-1,allsrc)
        d=np.where(~ink,-1,allsrc)
        ids=np.flatnonzero(w.max(1)>d.max(1))
        assert np.array_equal(ids,rows)
        assert np.array_equal(positions,np.column_stack([w[ids].argmax(1),d[ids].argmax(1)]))
        result[key]=dict(n=len(kd),selected=len(ids),max_err=errors.max(0).tolist(),
                         mean_err=errors.mean(0).tolist())
        assert errors.mean()<.01,errors.mean()
    return result

@t.inference_mode()
def run(j):
    enc=wait_for("ink_paths",j)
    score=wait_for("ink_select",j)
    rep=wait_for("ink_retrieval",j)
    eff=wait_for("ink_effect",j)
    for f,h in [(f"ip_choices{j}.npz",score["sha"]),(f"ip_vectors{j}.npy",enc["sha"]),
                (f"ip_effect{j}.npz",eff["sha"]),(f"ip_native{j}.npz",rep["sha"]),
                (f"ink_mass{j}.npy",enc["mass"])]:
        assert file_hash(f)==h
    v,m=loadce(j)
    Z=np.load(f"ip_vectors{j}.npy",mmap_mode="r")
    idx=np.load(f"ip_choices{j}.npz")
    ink=np.load(f"ink_mass{j}.npy")>0
    result={}
    for name,(ids,k) in panels(len(m.G)).items():
        result[name]=independent_sets(Z,m.G[ids],k,idx[name],idx[name+"_scores"],ink)
        print("sets replayed",j,name,result[name],flush=True)
    L,Y=target(j)
    gl=L.cpu();y=Y.cpu()
    obs=dict(np.load(f"ip_native{j}.npz"))
    assert np.array_equal(obs["y"],y.numpy())
    obs["ink"]=ink
    cache=np.load(f"ip_effect{j}.npz")
    result["intervention"]=interventional_check(j,cache,Z,obs,y,gl,m)
    result["kd"]=selected_scan(v,m.G,idx["full"],obs["full"],y,gl,j)
    save("ink_recheck",j,result)

if __name__=="__main__":
    init()
    for j in "12":run(j)
    print("DONE")
