"""Kaggle-only covariance feasibility; no fitted retrieval rule."""
import sys,json,hashlib,time
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'semantic-moment-feasibility'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load

def spectrum(a):
    e=torch.linalg.eigvalsh((a+a.T)/2)
    return dict(trace=float(a.trace()),minimum=float(e.min()),maximum=float(e.max()),negative_count=int((e< -1e-10).sum()),negative_mass=float(-e.clamp_max(0).sum()),frobenius=float(a.norm()))

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,labels,x=load('photo',classes);x=x.double().cuda()
    z=torch.load(P/'photo.pt',weights_only=True).double().cuda()
    # Normalize explicitly to separate mathematical feasibility from cache roundoff.
    norm_error=dict(image=float((x.norm(dim=1)-1).abs().max()),text=float((z.norm(dim=1)-1).abs().max()))
    x=x/x.norm(dim=1,keepdim=True);z=z/z.norm(dim=1,keepdim=True)
    mx=x.mean(0);mz=z.mean(0);M=x.T@x/len(x);B=z.T@z/len(z)
    C=M-mx[:,None]*mx[None];T=B-mz[:,None]*mz[None]
    ev,V=torch.linalg.eigh(C);assert ev.min()>0
    inv=(V*ev.rsqrt()[None])@V.T
    limit=torch.linalg.eigvalsh(inv@T@inv).max();rho=limit.rsqrt()
    shifted=C-T;maximal=C-rho.square()*T
    assert torch.linalg.eigvalsh(maximal).min()>-1e-10
    actual_means=[];counts=[]
    for c in range(len(classes)):
        part=x[labels.to(x.device)==c];actual_means.append(part.mean(0));counts.append(len(part))
    means=torch.stack(actual_means);pi=x.new_tensor(counts)/len(x)
    actual_second=(means.T*pi)@means;within=M-actual_second
    direct=torch.zeros_like(M)
    for c,mu in enumerate(means):
        centered=x[labels.to(x.device)==c]-mu;direct+=centered.T@centered/len(x)
    error=float((direct-within).abs().max());assert error<1e-12
    report=dict(split=split,gallery=len(x),concepts=len(z),norm_error_before_normalization=norm_error,first_moment_error=float((mx-mz).norm()),raw_covariance=spectrum(M-B),mean_aligned_covariance=spectrum(shifted),max_feasible_centered_scale=float(rho),at_max_scale=spectrum(maximal),label_assisted_actual_means=dict(mean_norm=float(means.norm(dim=1).mean()),covariance=spectrum(within),decomposition_error=error),seconds=time.time()-start,no_gradients_or_training=True,diagnostic_only=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main(sys.argv[1])
