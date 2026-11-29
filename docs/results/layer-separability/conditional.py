"""Label-assisted error overlap on fixed pairs; no retrieval algorithm."""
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
        decisions={}
        for name,x in a['features'].items():
            x=x.cuda();y=b['features'][name].cuda();deltas=[]
            for off in range(0,len(x),128):
                z=x[off:off+128,None]
                deltas.append((z*(y[p[off:off+128]]-y[n[off:off+128]])).sum(-1).cpu())
            decisions[name]=torch.cat(deltas)>0
        semantic=decisions.pop('semantic');wrong=~semantic;right=semantic
        counts={}
        for name,correct in decisions.items():
            counts[name]=dict(correct_on_semantic_errors=int((correct&wrong).sum()),semantic_error_count=int(wrong.sum()),wrong_on_semantic_correct=int((~correct&right).sum()),semantic_correct_count=int(right.sum()))
        union=torch.stack(list(decisions.values())).any(0)
        report[direction]=dict(conditions=counts,all_layer_label_oracle_corrections=int((union&wrong).sum()),semantic_error_count=int(wrong.sum()),total_pairs=semantic.numel(),ties_counted_as_incorrect=True)
    report.update(diagnostic_only=True,uses_labels_only_for_evaluation=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/(split+'-conditional.json')).write_text(json.dumps(report,indent=2))
    for direction in ('sketch_to_photo','photo_to_sketch'):
        d=report[direction];ranked=sorted(d['conditions'].items(),key=lambda kv:-kv[1]['correct_on_semantic_errors'])
        print(direction,'semantic_errors',d['semantic_error_count'],'oracle_corrections',d['all_layer_label_oracle_corrections'],'best',ranked[:3],flush=True)

if __name__=='__main__':main(sys.argv[1])
