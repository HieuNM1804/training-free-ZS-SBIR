"""Independent replay using direct positive and negative scores on Kaggle."""
import sys,json,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'layer-domain-separability-audit'

@torch.inference_mode()
def main():
    assert P.is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    result={}
    for split in ('sketchy_1','sketchy_2'):
        r=json.loads((O/(split+'.json')).read_text());path=O/(split+'.pt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['evidence_sha256']
        rows=torch.load(path,weights_only=True);saved=torch.load(O/(split+'-features.pt'),weights_only=True)
        errors={}
        for direction,entry in rows.items():
            source,target=direction.split('_to_');a=saved[source];b=saved[target]
            pos=entry['positive'];neg=entry['negative']
            assert (b['labels'][pos]==a['labels'][:,None]).all()
            assert (b['labels'][neg]!=a['labels'][:,None]).all()
            if source==target:assert (pos!=torch.arange(len(pos))[:,None]).all()
            metrics={}
            for name,data in entry['conditions'].items():
                x=a['features'][name][:32].double().cuda();y=b['features'][name].double().cuda()
                p=pos[:32].cuda();n=neg[:32].cuda()
                positive=(x[:,None]*y[p]).sum(-1);negative=(x[:,None]*y[n]).sum(-1)
                delta=positive-negative;wins=((delta>0).double()+.5*(delta==0).double()).mean(1).cpu()
                err=float((wins-data['per_anchor_wins'][:32]).abs().max())
                metrics[name]=err
                assert err<=1/32,err
            errors[direction]=metrics
        result[split]=dict(fp64_subset_replay_max_win_errors=errors)
    result.update(source_hashes_verified=True,pair_label_checks=True,verification_subset='first 32 anchors per direction; all 26 representations',verify_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
