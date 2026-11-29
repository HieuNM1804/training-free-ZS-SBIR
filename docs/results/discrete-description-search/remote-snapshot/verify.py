"""Validate finite search monotonicity and paired target retrieval metrics."""
import json,hashlib,torch
from pathlib import Path
R=Path('/kaggle/working/clip-rank/discrete-description-search')

@torch.inference_mode()
def main():
    torch.set_num_threads(1);checks=[]
    for split in ('sketchy_1','sketchy_2'):
        meta=json.loads((R/(split+'.json')).read_text());path=R/(split+'.pt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['evidence_sha256']
        rows=torch.load(path,weights_only=True)
        assert rows['indices'].unique().numel()==256
        for name,m in meta['conditions'].items():
            ap,pr=rows[name+'_ap'],rows[name+'_p']
            assert torch.isfinite(ap).all() and torch.isfinite(pr).all()
            assert ((ap>=0)&(ap<=1.00001)).all()
            assert abs(100*ap.mean().item()-m['mAP'])<3e-5
            assert abs(100*pr.mean().item()-m['precision'])<3e-5
            assert abs((100*(ap-rows['baseline_ap'])).mean().item()-m['delta_mAP'])<3e-5
        for step in (2,3):
            assert (rows[str(step)+'_source_cosine']>=rows[str(step-1)+'_source_cosine']-1e-6).all()
        gained=rows['3_source_cosine']>rows['1_source_cosine']+1e-6
        transfer=100*(rows['search3_ap']-rows['single_ap'])
        checks.append({'split':split,'conditions':len(meta['conditions']),'queries':len(gained),'source_fit_improved':int(gained.sum()),'target_AP_decreased_despite_better_source_fit':int((gained&(transfer< -1e-4)).sum()),'search3_minus_single_mAP':transfer.mean().item(),'mean_source_gain':(rows['3_source_cosine']-rows['1_source_cosine']).mean().item()})
        assert meta['no_gradients_or_training']
    manifest=json.loads((R/'source-manifest.json').read_text())
    for name,digest in manifest.items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest
    report={'all_checks_passed':True,'checks':checks,'scope':'fixed finite-search monotonicity, stored metrics, hashes and model invariants; no novelty or universal impossibility claim'}
    (R/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
