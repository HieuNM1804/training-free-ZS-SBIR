from pathlib import Path
import sys,json,time,hashlib
from caption import P,load,generate,fingerprint
import torch
from text_features import encode
from evaluation import data,score,evaluate_pairs
B=P.parent

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir()
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((B/'sketchy/classes.json').read_text())[split]
    data.CACHE=B/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);gallery,gl,g=data.load('photo',classes)
    old=torch.load(B/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    selected=old['selected'][:128];chosen=[paths[i] for i in selected.tolist()]
    model,processor,info=load();before=fingerprint(model)
    captions,tokens=generate(model,processor,chosen)
    blank,blank_tokens=generate(model,processor,[None],batch_size=1)
    repeat,repeat_tokens=generate(model,processor,chosen[:4],batch_size=1)
    after=fingerprint(model);assert before==after
    repeated_equal=[a==b for a,b in zip(captions[:4],repeat)]
    del model,processor;torch.cuda.empty_cache()
    record=dict(split=split,paths=chosen,captions=captions,tokens=tokens,blank=blank,blank_tokens=blank_tokens,repeat=repeat,repeat_tokens=repeat_tokens,repeat_equal=repeated_equal,loading_info=info,parameter_hash_before=before,parameter_hash_after=after)
    (P/(split+'-captions.json')).write_text(json.dumps(record,indent=2))
    assert all(repeated_equal),repeated_equal
    features,text_checks=encode(captions+blank)
    pairs,permutation=score(q,g,ql,gl,selected,features)
    reports,saved,checks=evaluate_pairs(pairs,ql[selected],gl,split)
    error=float((saved['baseline_ap']-old['baseline_ap'][:128]).abs().max())
    assert error<2e-6,error
    saved.update(selected=selected,query_labels=ql[selected],gallery_labels=gl,caption_features=features,permutation=permutation)
    torch.save(saved,P/(split+'.pt'))
    out=dict(split=split,reports=reports,checks=checks,baseline_replay=error,text_checks=text_checks,seconds=time.time()-start,gradients=False,training=False,novelty='low; caption evidence diagnosis',query_count=128,gallery_count=len(gallery))
    (P/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
