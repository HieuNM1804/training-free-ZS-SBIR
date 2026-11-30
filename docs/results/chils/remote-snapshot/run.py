from pathlib import Path
import sys,json,time
import torch
from hierarchy import mapping,verify
from readout import readouts
P=Path('/kaggle/working/clip-rank');O=P/'chils-sbir-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from metrics import evaluate

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();checks=dict(fixture=verify());classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True);sel=old['selected']
    assert torch.equal(ql[sel],old['query_labels']) and torch.equal(gl,old['gallery_labels'])
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda();q=q.cuda();g=g.cuda()
    d=torch.load(P/'public-vocabulary-control/drawing-bank.pt',weights_only=True)
    p=torch.load(P/'public-vocabulary-control/photo-bank.pt',weights_only=True)
    assert d['words']==p['words'];parents=json.loads((P/'words.json').read_text())
    ids,groups,meta=mapping(d['words'],parents);groups=groups.cuda()
    qa=readouts(q[sel],db,d['bank'][ids].cuda(),groups);ga=readouts(g,pb,p['bank'][ids].cuda(),groups)
    for name,scale in [('baseline',100),('double_scale',200)]:
        qa[name]=(scale*q@db.T).softmax(-1).mean(1)[sel];ga[name]=(scale*g@pb.T).softmax(-1)
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl);reports={};base=None
    for name in ['baseline','double_scale','chils','child_only','permuted']:
        ap,pr,checks[name]=evaluate(qa[name],ga[name],ql[sel],gl,split)
        if base is None:
            base=ap;checks['baseline_replay']=float((base-old['baseline_ap']).abs().max());assert checks['baseline_replay']<2e-6
        saved[name+'_ap']=ap;saved[name+'_precision']=pr;reports[name]=data.summary(ap,pr,base)
        print(name,reports[name],flush=True)
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,checks=checks,mapping=meta,seconds=time.time()-start,gradients=False,training=False,novelty='low, adapted CHiLS')
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)