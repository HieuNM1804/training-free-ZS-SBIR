"""Verify independent-query behavior and the stored paired retrieval evidence."""
import sys,json,hashlib,torch
from pathlib import Path
P=Path('/kaggle/working/clip-rank');O=P/'tca-independent-sbir'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from dataset import Images
from condense import encode,coreset

@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().eval();del ck
    m=m.float();m.requires_grad_(False)
    classes=json.loads((P/'sketchy/classes.json').read_text())['sketchy_1']
    paths,_,_=load('sketch',classes);dataset=Images(paths)
    x=torch.stack((dataset[0],dataset[1])).cuda().float()
    errors={}
    for mode in ('tca','evit','permuted'):
        for rate in (.1,.2):
            batch,counts=encode(m,x,mode,rate)
            separate=torch.cat([encode(m,v[None],mode,rate)[0] for v in x])
            error=(batch-separate).abs().max().item();assert error<1e-5,(mode,rate,error)
            errors[str((mode,rate))]=dict(max_error=error,token_counts=counts)
    equal=torch.ones(2,6,8,device='cuda',dtype=torch.float16)
    assert torch.isfinite(coreset(equal)).all()
    checks=[]
    for split in ('sketchy_1','sketchy_2'):
        a=json.loads((O/(split+'.json')).read_text());f=O/(split+'.pt')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==a['evidence_sha256']
        rows=torch.load(f,weights_only=True)
        assert rows['indices'].unique().numel()==a['queries']
        for name,metrics in a['conditions'].items():
            ap,pr=rows[name+'_ap'],rows[name+'_p']
            assert torch.isfinite(ap).all() and torch.isfinite(pr).all()
            assert abs(100*ap.mean().item()-metrics['mAP'])<3e-5
            assert abs(100*pr.mean().item()-metrics['precision'])<3e-5
            assert abs((100*(ap-rows['baseline_ap'])).mean().item()-metrics['delta_mAP'])<3e-5
        checks.append({'split':split,'conditions':len(a['conditions']),'parameter_sha256':a['parameter_sha256']})
    out={'all_checks_passed':True,'batch_independence':errors,'metric_checks':checks,'scope':'sampled batch independence, finite degenerate coreset, stored metrics and invariants; not novelty'}
    (O/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

if __name__=='__main__':main()
