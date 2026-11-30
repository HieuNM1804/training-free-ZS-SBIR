"""Recover exact saved partitions and frozen target banks on Kaggle only."""
from pathlib import Path
import hashlib,json,sys,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');R=P/'fresh-runtime-recovery'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'runtime-recovery'),str(P/'two-mechanism-feasibility')]
import data
from native_clip import build_model
from prompts import OfflineTokenizer
from banks import neighbors
from verify import metric

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.time();root=P/'target-vocabulary-full'
    meta=json.loads((root/(split+'.json')).read_text())
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);gpaths,gl,g=data.load('photo',classes)
    assert hashlib.sha256(json.dumps(paths).encode()).hexdigest()==meta['query_paths_sha256']
    assert hashlib.sha256(json.dumps(gpaths).encode()).hexdigest()==meta['gallery_paths_sha256']
    full=torch.load(root/(split+'.pt'),weights_only=True)
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    sel=old['selected'];assert torch.equal(ql,full['query_labels']) and torch.equal(gl,full['gallery_labels'])
    assert torch.equal(ql[sel],old['query_labels']) and torch.equal(gl,old['gallery_labels'])
    prior=json.loads((P/'coupled-tree-inference-control'/(split+'.json')).read_text())
    assert [paths[i] for i in sel.tolist()]==prior['selected_paths']
    qa,ga=old['partitions']['budget'];assert len(qa)==len(q) and len(ga)==len(g)
    # build() uses only these archived atom labels, not the discarded tree nodes.
    torch.save({'query':{'atoms':qa},'photo':{'atoms':ga}},P/'coupled-tree-inference-control'/(split+'-trees.pt'))
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);assert before==meta['parameter_hash_before']
    tokenizer=OfflineTokenizer(P);v=meta['vocabulary'];extra=v['missing']+v['random_additions']
    words=json.loads((P/'words.json').read_text())
    canon=lambda s:' '.join(s.lower().replace('_',' ').replace('-',' ').split())
    lookup={canon(w):i for i,w in enumerate(words)}
    assert [canon(c) for c in classes]==v['class_names']
    assert [n for n in v['class_names'] if n not in lookup]==v['missing']
    result={name:{} for name in ['baseline','augmented','closed','random_augmented']}
    for role,prefix in [('drawing','a drawing of a '),('photo','a photo of the ')]:
        native=torch.load(P/(role+'.pt'),weights_only=True).cuda()
        encoded=normalize(model.encode_text(tokenizer([prefix+n+'.' for n in extra]).cuda()).float(),dim=1)
        union=torch.cat([native,encoded[:len(v['missing'])]])
        ids=[lookup[n] if n in lookup else len(words)+v['missing'].index(n) for n in v['class_names']]
        result['baseline'][role]=native;result['augmented'][role]=union
        result['closed'][role]=union[ids];result['random_augmented'][role]=torch.cat([native,encoded[len(v['missing']):]])
    after=digest(model);assert before==after
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    del model
    torch.save({k:{r:x.cpu() for r,x in b.items()} for k,b in result.items()},root/(split+'-banks.pt'))
    q=q.cuda();g=g.cuda();bank=result['baseline']
    qp=(100*q[sel]@bank['drawing'].T).softmax(-1).mean(1);gp=(100*g@bank['photo'].T).softmax(-1)
    ap,precision=metric(qp,gp,ql[sel],gl,split)
    ap_error=float((ap-full['baseline_ap'][sel]).abs().max())
    precision_error=float((precision-full['baseline_precision'][sel]).abs().max())
    assert ap_error<2e-6 and precision_error<2e-6,(ap_error,precision_error)
    ids=neighbors(g);torch.save({'neighbors':ids.cpu()},P/'two-mechanism-feasibility'/(split+'-banks.pt'))
    report={'split':split,'queries':len(q),'gallery':len(g),'baseline_subset_ap_error':ap_error,
            'baseline_subset_precision_error':precision_error,'parameter_hash_before':before,'parameter_hash_after':after,
            'archived_atom_labels_reused':True,'path_and_label_identity':True,'gradients':False,'training':False,'seconds':time.time()-start}
    (R/(split+'-dependencies.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1])
