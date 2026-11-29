"""Paired uncertainty and full metric verification, executed only in Kaggle."""
import json,hashlib,torch
from pathlib import Path
R=Path('/kaggle/working/clip-rank/waffle-sbir-prior-art')

@torch.inference_mode()
def main():
    torch.set_num_threads(1);generator=torch.Generator().manual_seed(73142)
    checks=[];uncertainty={}
    stems=[s+'-'+v for s in ('sketchy_1','sketchy_2') for v in ('pilot','full','norm')]+['tuberlin-full']
    for stem in stems:
        meta=json.loads((R/(stem+'.json')).read_text())
        path=R/(stem+'.pt');assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['evidence_sha256']
        rows=torch.load(path,weights_only=True)
        for name,score in meta['conditions'].items():
            ap,pr=rows[name+'_ap'],rows[name+'_p']
            assert torch.isfinite(ap).all() and torch.isfinite(pr).all()
            assert ((ap>=0)&(ap<=1.00001)).all()
            assert abs(100*ap.mean().item()-score['mAP'])<3e-5
            assert abs(100*pr.mean().item()-score['precision'])<3e-5
            delta=100*(ap-rows['baseline_ap'])
            assert abs(delta.mean().item()-score['delta_mAP'])<3e-5
            if stem.endswith('full'):
                draws=[]
                for _ in range(20):
                    draws.append(delta[torch.randint(len(delta),(250,len(delta)),generator=generator)].mean(1))
                labels=rows['labels'];per_class=torch.stack([delta[labels==c].mean() for c in labels.unique()])
                macro=per_class[torch.randint(len(per_class),(5000,len(per_class)),generator=generator)].mean(1)
                uncertainty[stem+'/'+name]={'query_delta':delta.mean().item(),'query_ci95':torch.cat(draws).quantile(torch.tensor([.025,.975])).tolist(),'class_delta':per_class.mean().item(),'class_ci95':macro.quantile(torch.tensor([.025,.975])).tolist(),'improved_classes':int((per_class>0).sum()),'classes':len(per_class)}
        checks.append({'artifact':stem,'conditions':len(meta['conditions']),'queries':len(rows['indices']),'sha256':meta['evidence_sha256']})
    result={'all_checks_passed':True,'verified_conditions':sum(x['conditions'] for x in checks),'checks':checks,'paired_uncertainty':uncertainty,'bootstrap_seed':73142,'replicates':5000,'limitations':'Sketchy used for selection; query intervals ignore shared subject dependence; class intervals report macro averages; TU is a reused project benchmark, not a pristine held-out dataset.'}
    (R/'paired-verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
