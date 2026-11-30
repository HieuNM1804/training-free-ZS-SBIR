from pathlib import Path
import sys,json,time,hashlib
import torch
from inference import P,load_model,fingerprint,encode
from analysis import report
B=P.parent
sys.path.insert(0,str(B/'contour-occupancy'))
import data

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((B/'sketchy/classes.json').read_text())[split]
    data.CACHE=B/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);gallery,gl,g=data.load('photo',classes)
    old=torch.load(B/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True);sel=old['selected']
    gs=torch.randperm(len(g),generator=torch.Generator().manual_seed(137))[:2048]
    qpaths=[paths[i] for i in sel.tolist()];gpaths=[gallery[i] for i in gs.tolist()]
    model=load_model();before=fingerprint(model)
    dq,qcheck=encode(model,qpaths);dg,gcheck=encode(model,gpaths)
    after=fingerprint(model);assert before==after;del model;torch.cuda.empty_cache()
    q=q[sel,0];g=g[gs];ql=ql[sel];gl=gl[gs]
    db=torch.load(B/'drawing.pt',weights_only=True);pb=torch.load(B/'photo.pt',weights_only=True)
    sq=(100*q.cuda()@db.cuda().T).softmax(-1).cpu();sg=(100*g.cuda()@pb.cuda().T).softmax(-1).cpu()
    embeddings=dict(dinov2=dict(q=dq,g=dg),clip_visual=dict(q=q,g=g),clip_semantic=dict(q=sq,g=sg))
    stats,arrays=report(embeddings,dict(q=ql,g=gl))
    torch.save(dict(embeddings=embeddings,query_labels=ql,gallery_labels=gl,selected=sel,gallery_selected=gs,auc={k:{n:torch.from_numpy(v) for n,v in row.items()} for k,row in arrays.items()}),P/(split+'.pt'))
    out=dict(split=split,stats=stats,query_paths=qpaths,gallery_paths=gpaths,query_checks=qcheck,gallery_checks=gcheck,
        parameter_hash_before=before,parameter_hash_after=after,seconds=time.time()-start,gradients=False,training=False,
        representation='additional frozen DINOv2 ViT-S/14; diagnostic only; original views')
    (P/(split+'.json')).write_text(json.dumps(out,indent=2,allow_nan=False));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)