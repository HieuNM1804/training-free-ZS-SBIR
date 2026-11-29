"""Verify every seed; report variability without selecting the highest score."""
import json,torch,hashlib
from pathlib import Path
R=Path('/kaggle/working/clip-rank/waffle-seed-robustness')

@torch.inference_mode()
def main():
    torch.set_num_threads(1);checks=[];summaries={};descriptors=[]
    for role in ('drawing','photo'):
        a=json.loads((R/(role+'.json')).read_text())
        assert a['no_gradients_or_training']
        assert hashlib.sha256((R/(role+'.pt')).read_bytes()).hexdigest()==a['bank_sha256']
        descriptors.append(a['descriptors'])
    assert descriptors[0]==descriptors[1]
    for split in ('sketchy_1','sketchy_2'):
        a=json.loads((R/(split+'.json')).read_text());f=R/(split+'.pt')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==a['evidence_sha256']
        rows=torch.load(f,weights_only=True)
        assert rows['indices'].unique().numel()==768
        for seed,metrics in a['conditions'].items():
            ap,pr=rows[seed+'_ap'],rows[seed+'_p']
            assert torch.isfinite(ap).all() and torch.isfinite(pr).all()
            assert abs(100*ap.mean().item()-metrics['mAP'])<3e-5
            assert abs(100*pr.mean().item()-metrics['precision'])<3e-5
            assert abs((100*(ap-rows['baseline_ap'])).mean().item()-metrics['delta_mAP'])<3e-5
        gains=torch.tensor([m['delta_mAP'] for m in a['conditions'].values()])
        summaries[split]={'mean_delta':gains.mean().item(),'seed_standard_deviation':gains.std().item(),'minimum_delta':gains.min().item(),'maximum_delta':gains.max().item(),'positive_seeds':int((gains>0).sum()),'number_of_seeds':len(gains),'seed42_replay_delta':a['conditions']['42']['delta_mAP']}
        checks.append({'split':split,'conditions':len(a['conditions']),'tensor_sha256':a['evidence_sha256']})
    manifest=json.loads((R/'source-manifest.json').read_text())
    for name,digest in manifest.items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest
    result={'all_checks_passed':True,'checks':checks,'summaries':summaries,'novelty':'low; no method selected','limitations':'Five descriptor draws on the same repeatedly inspected query samples; seed variability is not dataset or subject generalization.'}
    (R/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
