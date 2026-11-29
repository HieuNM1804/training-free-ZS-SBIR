"""Verify archived per-query metrics and source provenance in Kaggle."""
import json,hashlib,torch
from pathlib import Path
root=Path('/kaggle/working/clip-rank/value-spectrum-control')
verified=[]
for split in ('sketchy_1','sketchy_2'):
    report=json.loads((root/f'{split}.json').read_text())
    artifact=root/f'{split}.pt'
    assert hashlib.sha256(artifact.read_bytes()).hexdigest()==report['evidence_sha256']
    rows=torch.load(artifact,weights_only=True)
    assert len(rows['indices'])==768 and rows['indices'].unique().numel()==768
    for name,metrics in report['conditions'].items():
        ap,pr=rows[name+'_ap'],rows[name+'_p']
        assert torch.isfinite(ap).all() and torch.isfinite(pr).all()
        assert ((ap>=0)&(ap<=1.00001)).all()
        assert abs(100*ap.mean().item()-metrics['mAP'])<3e-5
        assert abs(100*pr.mean().item()-metrics['precision'])<3e-5
        assert abs((100*(ap-rows['baseline_ap'])).mean().item()-metrics['delta_mAP'])<3e-5
    verified.append({'split':split,'conditions':len(report['conditions']),'tensor_sha256':report['evidence_sha256'],'identity_error':report['full_rank_identity_error']})
manifest=json.loads((root/'source-manifest.json').read_text())
for name,checksum in manifest.items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==checksum,name
out={'verified':verified,'all_checks_passed':True,'scope':'stored AP, precision, deltas, IDs and original uploaded source; not a proof of novelty or generalization'}
(root/'verification.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
