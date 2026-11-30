"""Transductive cross-domain graph control, explicitly not a new method."""
from pathlib import Path
import sys,json,time,hashlib
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'lame-cross-domain-control'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate,summary
from inference import affinity_edges,matrix,solve,verify_fixture

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    # Respect currently active mechanism pilot; no duplicate jobs or model fits.
    primary=P/'target-mediated-context'
    while not (primary/(split+'.json')).is_file():
        log=primary/(split+'.log')
        if log.exists() and 'Traceback (most recent call last)' in log.read_text():break
        time.sleep(2)
    checks=verify_fixture()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    selected=torch.load(P/'dualprompt-sbir-control'/(split+'.pt'),weights_only=True)['selected']
    d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@d.T).softmax(-1).mean(1);gp=(100*g.cuda()@p.T).softmax(-1)
    nq=len(qp);ng=len(gp);n=nq+ng;unary=torch.cat((qp,gp))
    x=normalize(qp.sqrt(),dim=-1);z=normalize(gp.sqrt(),dim=-1)
    qr,qc=affinity_edges(x,x,True);gr,gc=affinity_edges(z,z,True)
    qgr,qgc=affinity_edges(x,z);gqr,gqc=affinity_edges(z,x)
    within=matrix(torch.cat((qr,gr+nq)),torch.cat((qc,gc+nq)),n)
    cross=matrix(torch.cat((qgr,gqr+nq)),torch.cat((qgc+nq,gqc)),n)
    rng=torch.Generator(device='cuda').manual_seed(137)
    random_qgc=qgc[torch.randperm(len(qgc),generator=rng,device='cuda')]
    random_gqc=gqc[torch.randperm(len(gqc),generator=rng,device='cuda')]
    null=matrix(torch.cat((qgr,gqr+nq)),torch.cat((random_qgc+nq,random_gqc)),n)
    degree=lambda a:torch.sparse.sum(a,dim=1).to_dense()
    assert torch.equal(degree(cross),degree(null))
    graphs={'separate':within,'joint':((within+cross)*.5).coalesce(),
            'permuted_cross':((within+null)*.5).coalesce(),'half_within':(within*.5).coalesce()}
    reports={};saved={'selected':selected,'query_labels':ql,'gallery_labels':gl};baseline=None
    for name,w in [('baseline',None)]+list(graphs.items()):
        if w is None:y=unary;energies=[]
        else:y,energies=solve(unary,w)
        ap,precision=evaluate(y[:nq][selected],y[nq:],ql[selected],gl,split)
        reports[name]=dict(**summary(ap,precision,baseline),iterations=len(energies),energy=energies)
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if baseline is None:baseline=ap
        print(name,json.dumps({k:v for k,v in reports[name].items() if k!='energy'}),flush=True)
    # Labels are first inspected for graph diagnosis after all inference/evaluation.
    qlc=ql.cuda();glc=gl.cuda()
    purity=dict(query=float((qlc[qr]==qlc[qc]).float().mean()),photo=float((glc[gr]==glc[gc]).float().mean()),
        cross_q_to_g=float((qlc[qgr]==glc[qgc]).float().mean()),cross_g_to_q=float((glc[gqr]==qlc[gqc]).float().mean()),
        null_q_to_g=float((qlc[qgr]==glc[random_qgc]).float().mean()))
    saved['edges']={k:t.cpu() for k,t in dict(qr=qr,qc=qc,gr=gr,gc=gc,qgr=qgr,qgc=qgc,gqr=gqr,gqc=gqc).items()}
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,transductive=True,novelty='low; LAME prior-art control',cohort_queries=nq,pilot_queries=len(selected),gallery=ng,
        reports=reports,checks=checks,degree_matched=True,purity=purity,gradients=False,training=False,parameters_fitted=0,
        seconds=time.time()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),inference_sha256=hashlib.sha256((O/'inference.py').read_bytes()).hexdigest())
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,json.dumps(purity),flush=True)

if __name__=='__main__':main(sys.argv[1])
