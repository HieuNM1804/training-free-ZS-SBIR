"""Exact shared-sign null for a label-assisted layer oracle; Kaggle only."""
import sys,json,hashlib
from pathlib import Path
import torch
O=Path('/kaggle/working/clip-rank/layer-domain-separability-audit')

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    saved=torch.load(O/(split+'-features.pt'),weights_only=True)
    pairs=torch.load(O/(split+'.pt'),weights_only=True);report={}
    for direction in ('sketch_to_photo','photo_to_sketch'):
        source,target=direction.split('_to_');a=saved[source];b=saved[target]
        p=pairs[direction]['positive'].cuda();n=pairs[direction]['negative'].cuda()
        signs={}
        for name,x in a['features'].items():
            x=x.cuda();y=b['features'][name].cuda();parts=[]
            for off in range(0,len(x),128):
                z=x[off:off+128,None]
                d=(z*(y[p[off:off+128]]-y[n[off:off+128]])).sum(-1)
                parts.append(d.sign().cpu())
            signs[name]=torch.cat(parts).flatten()
        wrong=signs.pop('semantic')<=0
        stack=torch.stack(list(signs.values()));valid=wrong&(stack!=0).all(0)
        s=stack[:,valid];positive=(s>0).all(0);negative=(s<0).all(0)
        mixed=~(positive|negative);total=int(valid.sum())
        pos=int(positive.sum());neg=int(negative.sum());mix=int(mixed.sum())
        actual=total-neg;expected=mix+.5*(pos+neg)
        assert pos+neg+mix==total
        assert torch.equal((s>0).any(0),~negative)
        report[direction]=dict(semantic_errors=int(wrong.sum()),eligible_non_tie_pairs=total,excluded_tie_pairs=int((wrong&~valid).sum()),representations=len(signs),all_correct=pos,all_wrong=neg,mixed=mix,observed_oracle_corrections=actual,shared_sign_null_expected_corrections=expected,observed_oracle_percent=100*actual/total,null_expected_percent=100*expected/total,observed_minus_null_points=100*(actual-expected)/total)
    report.update(diagnostic_only=True,null='one fair sign flip per pair shared across all readouts; exact expectation, no sampling',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/(split+'-oracle-null.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1])
