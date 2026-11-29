"""Stored metric validation and matched raster-detail contrasts on Kaggle."""
import json,hashlib,torch
from pathlib import Path
R=Path('/kaggle/working/clip-rank/token-grid-identification')

@torch.inference_mode()
def main():
    torch.set_num_threads(1);records=[]
    for split in ('sketchy_1','sketchy_2'):
        meta=json.loads((R/(split+'.json')).read_text());f=R/(split+'.pt')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==meta['evidence_sha256']
        rows=torch.load(f,weights_only=True)
        assert len(rows['indices'])==768 and rows['indices'].unique().numel()==768
        for name,metrics in meta['conditions'].items():
            ap,pr=rows[name+'_ap'],rows[name+'_p']
            assert torch.isfinite(ap).all() and torch.isfinite(pr).all()
            assert ((ap>=0)&(ap<=1.00001)).all()
            assert abs(100*ap.mean().item()-metrics['mAP'])<3e-5
            assert abs(100*pr.mean().item()-metrics['precision'])<3e-5
            assert abs((100*(ap-rows['baseline_ap'])).mean().item()-metrics['delta_mAP'])<3e-5
        contrasts={}
        for size in (320,448):
            difference=100*(rows['original'+str(size)+'_ap']-rows['limited'+str(size)+'_ap'])
            contrasts[str(size)]={'direct_minus_limited_mAP':difference.mean().item(),'paired_se':difference.std().item()/len(difference)**.5}
        records.append({'split':split,'verified_conditions':len(meta['conditions']),'identity_error':meta['identity_error'],'parameter_sha256':meta['parameter_sha256'],'contrasts':contrasts})
    manifest=json.loads((R/'source-manifest.json').read_text())
    for name,digest in manifest.items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest
    result={'all_checks_passed':True,'records':records,'scope':'stored paired metrics, source hashes and native forward check; no claim of novelty or universal resolution limits'}
    (R/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
