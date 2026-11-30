from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
P=Path('/kaggle/working/clip-rank');O=P/'target-side-oracle-audit'
sys.path.insert(0,str(P/'lexical-centroid-control'))
from readout import bootstrap

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    checks={};table={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        saved=torch.load(O/(split+'.pt'),weights_only=True)
        report=json.loads((O/(split+'.json')).read_text())
        q=saved['query_posterior'].numpy();g=saved['photo_posterior'].numpy()
        ql=saved['query_labels'].numpy();gl=saved['gallery_labels'].numpy();count=np.bincount(gl,minlength=q.shape[1])
        assert np.max(np.abs(q.sum(1)-1))<2e-6 and np.max(np.abs(g.sum(1)-1))<2e-6
        ap_errors=[];precision_errors=[];ties=0
        cutoff=200 if split=='sketchy_2' else len(gl);pk=200 if split=='sketchy_2' else 100
        for i,truth in enumerate(ql):
            probabilities=q[i];mask=np.arange(len(probabilities))!=truth
            if np.any(probabilities[mask]==probabilities[truth]):ties+=1;continue
            above=int(count[probabilities>probabilities[truth]].sum())
            hits=min(int(count[truth]),max(cutoff-above,0))
            positions=np.arange(1,hits+1,dtype=np.float64)
            ap=float(np.mean(positions/(above+positions))) if hits else 0.
            precision=min(int(count[truth]),max(pk-above,0))/pk
            ap_errors.append(abs(ap-float(saved['gallery_oracle_ap'][i])))
            precision_errors.append(abs(precision-float(saved['gallery_oracle_precision'][i])))
        assert max(ap_errors,default=0)<2e-6 and max(precision_errors,default=0)<2e-6
        assert torch.equal(saved['both_oracle_ap'],torch.ones(len(q)))
        table[split]={name:row['mAP'] for name,row in report['reports'].items()}
        for name,row in report['reports'].items():
            assert abs(float(saved[name+'_ap'].mean()*100)-row['mAP'])<2e-5
            assert report['checks'][name]['ap_max_error']<2e-6 and report['checks'][name]['precision_max_error']<2e-6
        relative=bootstrap(saved['query_oracle_ap'],saved['gallery_oracle_ap'],saved['query_labels'])
        relative['delta_mAP']=float((saved['query_oracle_ap']-saved['gallery_oracle_ap']).mean()*100)
        checks[split]={'gallery_oracle_block_formula_max_ap_error':max(ap_errors,default=0),
                       'gallery_oracle_block_formula_max_precision_error':max(precision_errors,default=0),
                       'block_formula_queries':len(ap_errors),'class_ties_excluded_from_formula':ties,
                       'query_oracle_vs_gallery_oracle':relative,'metric_checks':report['checks'],
                       'full_tensor_sha256':hashlib.sha256((O/(split+'.pt')).read_bytes()).hexdigest()}
        compact={k:v for k,v in saved.items() if k!='photo_posterior'}
        torch.save(compact,O/(split+'-compact.pt'))
    result={'splits':checks,'scores':table,'source_verified':True,'no_method_claim':True}
    (O/'verification.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
