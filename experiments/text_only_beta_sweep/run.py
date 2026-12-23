"""User-requested full sweep: text-only k=8, 20 evenly spaced beta values from 2 through 100."""
from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank')
B=P/'baseline-k8-sum-branch/package'
O=P/'text-only-beta-sweep-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split,_retrieval_metrics
from ablation_protocol import protocol
from types import SimpleNamespace

@torch.inference_mode()
def query(model,sketches,k,beta):
    result=[]
    for batch in sketches.split(128):
        q=normalize(batch.double(),dim=-1)
        q=normalize(q-(q@model.domain)@model.domain.T,dim=-1)
        semantic=normalize(q-(q@model.common)@model.common.T,dim=-1)
        q=normalize((semantic@model.input_basis)*model.input_scale,dim=-1)
        values,ids=(q@model.atoms.T).topk(k,dim=-1)
        weights=(beta*values).softmax(dim=-1)
        text=(model.target[ids]*weights[:,:,None]).sum(1)
        text=normalize(((text@model.output_basis)*model.output_scale)@model.output_basis.T,dim=-1)
        result.append(normalize(text,dim=-1).float())
    return torch.cat(result)

@torch.inference_mode()
def main(worker):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    official=protocol()
    constants=torch.load(B/'constants.pt',map_location='cuda',weights_only=True)
    # Deliberately exclude transport matrices: the query cannot access them.
    model=SimpleNamespace(**{n:v.double() for n,v in constants.items() if n not in ['rotation_left','rotation_right']})
    del constants
    cfg=json.loads((B/'config.json').read_text())
    for name,digest in cfg['assets'].items():
        assert hashlib.sha256((B/name).read_bytes()).hexdigest()==digest
    references={r['split']:r for r in json.loads((B/'reference-results.json').read_text())}
    assert torch.allclose(model.atoms.norm(dim=-1),torch.ones(601,device='cuda',dtype=torch.float64),atol=1e-5)
    k=8
    grid=[2.0+98.0*i/19 for i in range(20)]
    indices=list(range(20))[worker::2]
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        q,g,ql,gl,coverage=load_split(split)
        assert len(q)==references[split]['queries'] and len(g)==references[split]['gallery']
        for index in indices:
            beta=grid[index]
            out=O/f'{split}-b{index:02d}.json'
            assert not out.exists(),str(out)
            start=time.time();x=query(model,q,k,beta)
            batch_error=float((x[:17]-torch.cat([query(model,z[None],k,beta) for z in q[:17]])).abs().max())
            assert batch_error<1e-6,batch_error
            ap,pr,mk,pk=_retrieval_metrics(x,g,ql,gl,split)
            report=dict(method='text-only601-softmax-cosine',split=split,k=k,beta=beta,beta_index=index,
                softmax_scope='selected top-k',weight_sum=1.,multiply_weights_by_k=False,
                cosine_space='unchanged baseline semantic projection versus normalized atoms',
                text_weight=1.,transport_weight=0.,sketch_residual_weight=0.,wordnet=False,
                full_benchmark=True,queries=len(q),gallery=len(g),coverage=coverage,
                mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk,protocol=official,
                batch_error=batch_error,text_only=True,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                assets=cfg['assets'],training=False,gradients=False,augmentation=False,
                inductive=True,unseen_sweep=True,seconds=time.time()-start)
            out.write_text(json.dumps(report,indent=2))
            print('RESULT',json.dumps(report),flush=True)
        del q,g,x
    print('COMPLETE',worker,flush=True)

if __name__=='__main__':main(int(sys.argv[1]))
