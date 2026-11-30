"""Label-assisted diagnosis only: equivalence and lexical agreement are distinct."""
from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'lexical-agreement-diagnosis';L=P/'lame-cross-domain-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(L)]
from data import load,evaluate,summary
from inference import matrix,solve

def corr(x,y):
    x=x-x.mean();y=y-y.mean()
    return float((x*y).sum()/(x.square().sum()*y.square().sum()).sqrt().clamp_min(1e-20))

def inspect_edges(a,b,al,bl,row,col):
    same=al[row]==bl[col];equal=a.argmax(-1)[row]==b.argmax(-1)[col]
    agreement=(a[row]*b[col]).sum(-1)
    out=dict(edges=len(row),correct_fraction=float(same.float().mean()),
        lexical_disagreement_given_correct=float((~equal[same]).float().mean()),
        lexical_agreement_given_wrong=float(equal[~same].float().mean()),
        dot_given_correct=float(agreement[same].mean()),dot_given_wrong=float(agreement[~same].mean()))
    perclass=[]
    for c in al.unique():
        keep=same&(al[row]==c)
        if keep.any():perclass.append(float((~equal[keep]).float().mean()))
    out['macro_lexical_disagreement_given_correct']=sum(perclass)/len(perclass)
    return out,same,equal

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@d.T).softmax(-1).mean(1);gp=(100*g.cuda()@p.T).softmax(-1)
    qlc=ql.cuda();glc=gl.cuda();nq=len(qp);n=nq+len(gp);probs=torch.cat((qp,gp))
    saved=torch.load(L/(split+'.pt'),weights_only=True);sel=saved['selected'];e={k:v.cuda() for k,v in saved['edges'].items()}
    reports={};masks={}
    for key,a,b,al,bl,row,col in [('qg',qp,gp,qlc,glc,e['qgr'],e['qgc']),('gq',gp,qp,glc,qlc,e['gqr'],e['gqc']),('qq',qp,qp,qlc,qlc,e['qr'],e['qc']),('gg',gp,gp,glc,glc,e['gr'],e['gc'])]:
        reports[key],masks[key],_=inspect_edges(a,b,al,bl,row,col)
    within=matrix(torch.cat((e['qr'],e['gr']+nq)),torch.cat((e['qc'],e['gc']+nq)),n)
    # Label-assisted oracle removes incorrect edges; a matched random mask removes
    # the same number from every directed row. Neither is a deployable method.
    rng=torch.Generator(device='cuda').manual_seed(501)
    random_masks={}
    for name in ('qg','gq','qq','gg'):
        keep=masks[name].reshape(-1,5);count=keep.sum(1)
        order=torch.rand(keep.shape,generator=rng,device='cuda').argsort(1)
        random_masks[name]=(order<count[:,None]).flatten()
        assert torch.equal(random_masks[name].reshape(-1,5).sum(1),count)
    arms={}
    for label,choice in [('oracle',masks),('matched_random_drop',random_masks)]:
        qr=e['qr'][choice['qq']];qc=e['qc'][choice['qq']]
        gr=e['gr'][choice['gg']];gc=e['gc'][choice['gg']]
        qgr=e['qgr'][choice['qg']];qgc=e['qgc'][choice['qg']]
        gqr=e['gqr'][choice['gq']];gqc=e['gqc'][choice['gq']]
        arms[label]=matrix(torch.cat((qr,gr+nq,qgr,gqr+nq)),torch.cat((qc,gc+nq,qgc+nq,gqc)),n)*.5
    results={};arrays={'selected':sel}
    for name,w in arms.items():
        y,energy=solve(probs,w.coalesce())
        ap,precision=evaluate(y[:nq][sel],y[nq:],ql[sel],gl,split)
        results[name]=dict(**summary(ap,precision,saved['baseline_ap']),iterations=len(energy))
        arrays[name+'_ap']=ap;arrays[name+'_precision']=precision
        print(name,json.dumps(results[name]),flush=True)
    # Association with failure is descriptive; it is not a mediation estimate.
    true=masks['qg'].reshape(-1,5)
    different=(qp.argmax(1)[e['qgr']]!=gp.argmax(1)[e['qgc']]).reshape(-1,5)
    discordant=(true&different).float().mean(1)[sel.cuda()].cpu()
    wrong=(~true).float().mean(1)[sel.cuda()].cpu()
    delta=saved['joint_ap']-saved['baseline_ap']
    associations=dict(discordant_true_edges_vs_delta=corr(discordant,delta),wrong_edges_vs_delta=corr(wrong,delta))
    # Class means expose naming shifts without fitting any classifier or changing retrieval.
    profile=[];words=json.loads((P/'words.json').read_text())
    for c,name in enumerate(classes):
        a=qp[qlc==c].mean(0);b=gp[glc==c].mean(0)
        profile.append(dict(label=name,query_top=[words[i] for i in a.topk(5).indices.tolist()],photo_top=[words[i] for i in b.topk(5).indices.tolist()],dot=float(a@b)))
    out=dict(split=split,diagnostic_only=True,label_assisted=True,edge_statistics=reports,oracle_controls=results,associations=associations,
        class_profiles=profile,seconds=time.time()-start,gradients=False,training=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    torch.save(arrays,O/(split+'.pt'));(O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,json.dumps(reports),json.dumps(associations),flush=True)

if __name__=='__main__':main(sys.argv[1])
