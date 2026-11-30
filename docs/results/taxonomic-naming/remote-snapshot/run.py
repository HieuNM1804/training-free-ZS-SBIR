from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import torch
from inputs import P,load,nominate,group_labels,means
from analysis import summarize
O=P/'taxonomic-naming-diagnosis'

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();q,ql,g,gl,(qc,gc)=load(split)
    d=torch.load(P/'public-vocabulary-control/drawing-bank.pt',weights_only=True)
    p=torch.load(P/'public-vocabulary-control/photo-bank.pt',weights_only=True)
    assert d['words']==p['words'];db=d['bank'].cuda();pb=p['bank'].cuda()
    qi,qn,qs=nominate(q,db,qc,d['words']);gi,gn,gs=nominate(g,pb,gc,d['words'])
    prior=json.loads((P/'naming-domain-transfer'/(split+'.json')).read_text())
    assert sorted(set(qn))==sorted(prior['banks']['sketch_names'])
    assert sorted(set(gn))==sorted(prior['banks']['photo_names'])
    qkeep=torch.tensor([i for i,s in enumerate(qs) if s is not None]);gkeep=torch.tensor([i for i,s in enumerate(gs) if s is not None])
    taxonomy=np.array([[qs[i].wup_similarity(gs[j]) or 0. for j in gkeep.tolist()] for i in qkeep.tolist()])
    assert np.isfinite(taxonomy).all() and taxonomy.min()>=0 and taxonomy.max()<=1
    for i in qkeep[:4].tolist():
        assert abs(qs[i].wup_similarity(qs[i])-1)<1e-12
        for j in gkeep[:4].tolist():assert abs(qs[i].wup_similarity(gs[j])-gs[j].wup_similarity(qs[i]))<1e-12
    nq=(100*q.cuda()@torch.load(P/'drawing.pt',weights_only=True).cuda().T).softmax(-1).mean(1)
    ng=(100*g.cuda()@torch.load(P/'photo.pt',weights_only=True).cuda().T).softmax(-1)
    semantic=(means(nq,qc)@means(ng,gc).T)[qkeep][:,gkeep].cpu().numpy()
    scores=dict(taxonomy=taxonomy,literal=np.array([[qn[i]==gn[j] for j in gkeep.tolist()] for i in qkeep.tolist()],dtype=float),
        text=(db[qi[qkeep]]@pb[gi[gkeep]].T).cpu().numpy(),semantic=semantic)
    ql,qp=group_labels(ql,qc);gl,gp=group_labels(gl,gc)
    stats=summarize(scores,ql[qkeep].numpy(),gl[gkeep].numpy(),qp[qkeep].numpy(),gp[gkeep].numpy())
    coverage=dict(query_groups=[len(qkeep),len(qn)],gallery_groups=[len(gkeep),len(gn)],query_image_fraction=float(torch.isin(qc,qkeep).float().mean()),gallery_image_fraction=float(torch.isin(gc,gkeep).float().mean()))
    torch.save(dict(scores={k:torch.from_numpy(v) for k,v in scores.items()},ql=ql,gl=gl,qp=qp,gp=gp,qkeep=qkeep,gkeep=gkeep),O/(split+'.pt'))
    out=dict(split=split,stats=stats,coverage=coverage,query_names=qn,gallery_names=gn,query_synsets=[s.name() if s else None for s in qs],gallery_synsets=[s.name() if s else None for s in gs],seconds=time.time()-start,gradients=False,training=False)
    (O/(split+'.json')).write_text(json.dumps(out,indent=2,allow_nan=False));print('DONE',split,coverage,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)