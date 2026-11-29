"""Kaggle verification of parameter invariants, banks, scores and provenance."""
import json,hashlib,torch,sys
from pathlib import Path
P=Path('/kaggle/working/clip-rank/waffle-sbir-prior-art')

@torch.inference_mode()
def main(suffix='pilot'):
    records={};descriptors=[]
    for role in ('drawing','photo'):
        a=json.loads((P/(role+'.json')).read_text())
        assert a['grad_enabled'] is False and a['parameters_frozen'] is True
        assert len(a['parameter_sha256_before_and_after'])==64
        assert a['bank_sha256']==hashlib.sha256((P/(role+'.pt')).read_bytes()).hexdigest()
        banks=torch.load(P/(role+'.pt'),weights_only=True)
        for name,bank in banks.items():
            assert bank.shape==(601,512) and torch.isfinite(bank).all()
        assert torch.allclose(banks['waffle'],(banks['words']+banks['characters'])/2,atol=1e-6)
        descriptors.append(a['descriptors'])
        records[role]={'bank_sha256':a['bank_sha256'],'parameter_sha256':a['parameter_sha256_before_and_after']}
    assert descriptors[0]==descriptors[1]
    checks=[]
    for split in ('sketchy_1','sketchy_2'):
        stem=split+'-'+suffix
        a=json.loads((P/(stem+'.json')).read_text())
        assert hashlib.sha256((P/(stem+'.pt')).read_bytes()).hexdigest()==a['evidence_sha256']
        rows=torch.load(P/(stem+'.pt'),weights_only=True)
        assert rows['indices'].unique().numel()==a['queries']
        for name,m in a['conditions'].items():
            ap,pr=rows[name+'_ap'],rows[name+'_p']
            assert torch.isfinite(ap).all() and torch.isfinite(pr).all()
            assert abs(100*ap.mean().item()-m['mAP'])<3e-5
            assert abs(100*pr.mean().item()-m['precision'])<3e-5
            assert abs((100*(ap-rows['baseline_ap'])).mean().item()-m['delta_mAP'])<3e-5
        checks.append({'split':split,'queries':a['queries'],'conditions':len(a['conditions']),'tensor_sha256':a['evidence_sha256']})
    source=json.loads((P/'source-manifest.json').read_text())
    for name,digest in source.items():assert hashlib.sha256((P/name).read_bytes()).hexdigest()==digest
    result={'all_checks_passed':True,'scope':'stored numerical evidence and invariant checks, not novelty','banks':records,'checks':checks}
    (P/('verification-'+suffix+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'pilot')
