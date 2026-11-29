"""Validate full factorial attribution and the finite-reader oracle bound."""
import json,hashlib,torch
from pathlib import Path
R=Path('/kaggle/working/clip-rank/waffle-error-attribution')

@torch.inference_mode()
def main():
    checks=[]
    for split,n in [('sketchy_1',14179),('sketchy_2',12694)]:
        meta=json.loads((R/(split+'.json')).read_text())
        path=R/(split+'.pt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['evidence_sha256']
        rows=torch.load(path,weights_only=True)
        assert torch.equal(rows['indices'],torch.arange(n))
        assert len(rows['labels'])==n
        for name in ('native','query','gallery','both'):
            ap,pr=rows[name+'_ap'],rows[name+'_p']
            assert torch.isfinite(ap).all() and torch.isfinite(pr).all()
            assert ((ap>=0)&(ap<=1.00001)).all()
            if name in ('query','gallery'):
                assert abs(100*ap.mean().item()-meta['conditions'][name]['mAP'])<3e-5
                assert abs(100*pr.mean().item()-meta['conditions'][name]['precision'])<3e-5
        n_ap=rows['native_ap'];q=rows['query_ap'];g=rows['gallery_ap'];b=rows['both_ap']
        best=torch.stack((n_ap,q,g,b)).max(0).values
        assert abs(100*(best-n_ap).mean().item()-meta['oracle']['four_fixed_readers']['delta_mAP'])<3e-5
        assert ((best>=n_ap)&(best>=q)&(best>=g)&(best>=b)).all()
        interaction=100*(b-q-g+n_ap)
        assert abs(interaction.mean().item()-meta['effects']['interaction']['query_mean'])<3e-5
        checks.append({'split':split,'queries':len(n_ap),'reader_count':4,'oracle_delta_mAP':meta['oracle']['four_fixed_readers']['delta_mAP'],'tensor_sha256':meta['evidence_sha256']})
    manifest=json.loads((R/'source-manifest.json').read_text())
    for name,digest in manifest.items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest
    result={'all_checks_passed':True,'checks':checks,'scope':'fixed-reader empirical bound and exact stored metric identities; no impossibility claim for arbitrary new methods'}
    (R/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
