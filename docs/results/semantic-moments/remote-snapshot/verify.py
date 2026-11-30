"""Independent generalized-Rayleigh feasibility witness, Kaggle only."""
import sys,json,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'semantic-moment-feasibility'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load

@torch.inference_mode()
def main():
    assert P.is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    results={}
    for split in ('sketchy_1','sketchy_2'):
        old=json.loads((O/(split+'.json')).read_text())
        assert old['source_sha256']==hashlib.sha256((O/'audit.py').read_bytes()).hexdigest()
        classes=json.loads((P/'sketchy/classes.json').read_text())[split]
        _,_,x=load('photo',classes);x=x.double().cuda();x/=x.norm(dim=1,keepdim=True)
        z=torch.load(P/'photo.pt',weights_only=True).double().cuda();z/=z.norm(dim=1,keepdim=True)
        xc=x-x.mean(0);zc=z-z.mean(0)
        C=xc.T@xc/len(x);T=zc.T@zc/len(z)
        # Cholesky whitening is independent of audit.py's eigen whitening.
        L=torch.linalg.cholesky(C);left=torch.linalg.solve_triangular(L,T,upper=False)
        B=torch.linalg.solve_triangular(L,left.T,upper=False).T
        values,vectors=torch.linalg.eigh((B+B.T)/2);rho=values[-1].rsqrt()
        v=torch.linalg.solve_triangular(L.T,vectors[:,-1:],upper=True).flatten();v/=v.norm()
        ratio=(v@C@v)/(v@T@v)
        below=C-(.99*rho).square()*T;above=C-(1.01*rho).square()*T
        assert torch.linalg.eigvalsh(below).min()>0
        assert v@above@v<0
        assert abs(float(rho)-old['max_feasible_centered_scale'])<1e-8
        assert abs(float(ratio.sqrt()-rho))<1e-8
        # Raw trace identity applies to every convex prior, not just uniform.
        weights=(100*x.float()@z.float().T).softmax(-1).mean(0).double();weights/=weights.sum()
        raw=x.T@x/len(x)-(z.T*weights)@z
        assert abs(float(raw.trace()))<1e-12
        results[split]=dict(scale_cholesky=float(rho),critical_rayleigh_scale=float(ratio.sqrt()),above_limit_negative_witness=float(v@above@v),below_limit_min_eigen=float(torch.linalg.eigvalsh(below).min()),gallery_prior_trace=float(raw.trace()),gallery_prior_min_eigen=float(torch.linalg.eigvalsh(raw).min()))
    results['source_hashes_verified']=True
    results['verify_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (O/'verification.json').write_text(json.dumps(results,indent=2));print(json.dumps(results))

if __name__=='__main__':main()
