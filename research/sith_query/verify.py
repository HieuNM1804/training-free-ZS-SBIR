"""Verify stored SITH control metrics and report semantic-gain limitations."""
import json,hashlib,torch
from pathlib import Path
R=Path('/kaggle/working/clip-rank/sith-query-task-control')

@torch.inference_mode()
def main():
    checks=[]
    for split in ('sketchy_1','sketchy_2'):
        report=json.loads((R/(split+'.json')).read_text());path=R/(split+'.pt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==report['evidence_sha256']
        rows=torch.load(path,weights_only=True)
        assert rows['indices'].unique().numel()==768
        assert torch.equal(rows['native_ap'],rows['identity_ap'])
        for name,metrics in report['conditions'].items():
            ap,pr=rows[name+'_ap'],rows[name+'_p']
            assert torch.isfinite(ap).all() and torch.isfinite(pr).all()
            assert ((ap>=0)&(ap<=1.00001)).all()
            assert abs(100*ap.mean().item()-metrics['mAP'])<3e-5
            assert abs(100*pr.mean().item()-metrics['precision'])<3e-5
            assert abs((100*(ap-rows['baseline_ap'])).mean().item()-metrics['delta_mAP'])<3e-5
        assert report['identity_error']==0
        assert report['checks']['algebra_error']<1e-5
        assert report['no_gradients_or_training']
        for layer,a in report['checks']['decomposition'].items():
            assert a['identity_error']<1e-5 and a['kkt_max']<1e-5
        checks.append({'split':split,'conditions':len(report['conditions']),'gates':report['gate_statistics'],'decomposition':report['checks']['decomposition'],'query_minus_permuted':(100*(rows['query_ap']-rows['permuted_ap'])).mean().item()})
    manifest=json.loads((R/'source-manifest.json').read_text())
    for name,checksum in manifest.items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==checksum
    result={'all_checks_passed':True,'checks':checks,'scope':'stored metrics, source hashes, algebra checks and model invariants; not semantic identifiability or novelty'}
    (R/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
