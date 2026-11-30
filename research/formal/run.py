from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'formal-concept-feasibility'
sys.path.insert(0,str(P/'contour-occupancy'))
import data
from closure import binary_report,close,fixture

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    ref=json.loads((P/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths']
    lookup={name:i for i,name in enumerate(paths)};sel=torch.tensor([lookup[n] for n in ref]);q=q[sel];ql=ql[sel]
    drawing=torch.load(P/'drawing.pt',weights_only=True).cuda();photo=torch.load(P/'photo.pt',weights_only=True).cuda()
    gallery=binary_report(g,photo,16);truth=ql.cuda()[:,None]==gl.cuda()[None,:]
    saved=dict(selected=sel,query_labels=ql,gallery_labels=gl);reports={}
    for k in (1,4,8):
        query=binary_report(q,drawing,k,True);extent,intent=close(query,gallery)
        size=extent.sum(1);true=(extent&truth).sum(1);nonempty=size>0
        precision=true.float()/size.clamp_min(1);recall=true.float()/truth.sum(1)
        extra=intent.sum(1)-k
        reports[str(k)]=dict(queries=len(q),empty=int((~nonempty).sum()),nonempty=int(nonempty.sum()),
            extent_size_quantiles=size.float().quantile(torch.tensor([0.,.5,.9,1.],device='cuda')).tolist(),
            mean_added_words_nonempty=float(extra[nonempty].float().mean()) if nonempty.any() else None,
            mean_precision_nonempty=float(precision[nonempty].mean()) if nonempty.any() else None,
            mean_recall_all=float(recall.mean()),extent_invariance=True,idempotence=True)
        saved[str(k)]=dict(size=size.cpu(),true_count=true.cpu(),extra_words=extra.cpu(),precision=precision.cpu(),recall=recall.cpu())
        print(k,json.dumps(reports[str(k)]),flush=True)
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,fixture=fixture(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        selected_paths=ref,seconds=time.time()-start,gradients=False,training=False,diagnostic_only=True)
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
