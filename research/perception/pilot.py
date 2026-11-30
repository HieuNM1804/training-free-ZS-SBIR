"""Conditional nuisance inference baseline, no original-score fusion."""
from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'perception-context-sbir'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate,summary

def posterior(features,bank,generic):
    output={n:[] for n in ('uniform','classattr','classfree','permuted')};ent=[]
    perm=torch.randperm(bank.shape[1],generator=torch.Generator().manual_seed(137)).cuda()
    for x in features.split(128):
        logits=(100*x@bank.reshape(-1,512).T).reshape(len(x),601,-1)
        conditional=logits.softmax(1)
        context=(logits/3).logsumexp(1).softmax(1)
        other=(100*x@generic.T/3).softmax(1)
        output['uniform'].append(conditional.mean(2))
        output['classattr'].append((conditional*context[:,None]).sum(2))
        output['classfree'].append((conditional*other[:,None]).sum(2))
        output['permuted'].append((conditional*context[:,None,perm]).sum(2))
        ent.append(-(context*context.clamp_min(1e-30).log()).sum(1))
    return {k:torch.cat(v) for k,v in output.items()},float(torch.cat(ent).mean())

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    while not all((O/(r+'-encode.json')).exists() for r in ('drawing','photo')):time.sleep(2)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    selected=torch.load(P/'dualprompt-sbir-control'/(split+'.pt'),weights_only=True)['selected'];q=q[selected].cuda();ql=ql[selected];g=g.cuda()
    d=torch.load(O/'drawing-bank.pt',weights_only=True);p=torch.load(O/'photo-bank.pt',weights_only=True)
    qp,qe=posterior(q.reshape(-1,512),d['bank'].cuda(),d['generic'].cuda());qp={k:v.reshape(len(q),2,601).mean(1) for k,v in qp.items()}
    gp,ge=posterior(g,p['bank'].cuda(),p['generic'].cuda())
    oldd=torch.load(P/'drawing.pt',weights_only=True).cuda();oldp=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp['baseline']=(100*q@oldd.T).softmax(-1).mean(1);gp['baseline']=(100*g@oldp.T).softmax(-1)
    results={};saved={'selected':selected,'query_labels':ql,'gallery_labels':gl};base=None
    for name in ('baseline','classattr','classfree','uniform','permuted'):
        ap,precision=evaluate(qp[name],gp[name],ql,gl,split);results[name]=summary(ap,precision,base)
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if base is None:base=ap
        print(name,json.dumps(results[name]),flush=True)
    # Identity of conditional mixing at temperature1, on a bounded score fixture.
    fixture=torch.randn(7,11,5,device='cuda',generator=torch.Generator(device='cuda').manual_seed(42))
    conditional=fixture.softmax(1);context=fixture.logsumexp(1).softmax(1)
    recovered=(conditional*context[:,None]).sum(2)
    direct=fixture.reshape(7,-1).softmax(1).reshape(7,11,5).sum(2)
    error=float((recovered-direct).abs().max());assert error<1e-6
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=results,context_entropy=dict(sketch=qe,photo=ge),temperature=3,contexts=16,
        queries=len(q),gallery=len(g),seconds=time.time()-start,novelty='low; PerceptionCLIP adaptation',gradients=False,training=False,
        joint_marginal_identity_error=error,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),selected_paths=[paths[i] for i in selected.tolist()])
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
