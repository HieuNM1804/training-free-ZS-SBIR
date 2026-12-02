"""Diagnose continuous information preservation using only frozen text anchors."""
from pathlib import Path
import json, os, sys, time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'local-text-transport-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from transport_geometry import local_transport, one_anchor_transport


@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    source=normalize(bank['source'].double(),dim=-1);target=normalize(bank['target'].double(),dim=-1)
    # Full-rank text-only global control; no visual examples enter construction.
    u,s,vh=torch.linalg.svd((source.T@target).cpu(),full_matrices=False)
    global_rotation=(u@vh).cuda()
    assert float((global_rotation.T@global_rotation-torch.eye(512,device='cuda')).abs().max())<1e-10
    reference=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    metric=per_query_metrics()
    construction=dict(global_min_singular=float(s[-1]),global_anchor_error_before=float((source-target).square().sum(-1).mean()),
        global_anchor_error_after=float((source@global_rotation-target).square().sum(-1).mean()),k=8,scale=100.,
        scale_source='unchanged frozen CLIP checkpoint',training=False,gradients=False,visual_fitting=False)
    (O/'construction.json').write_text(json.dumps(construction,indent=2))
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        q,g,ql,gl,coverage=load_split(split)
        sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
        ix=sample['indices'];q=q[ix];ql=ql[ix];x=normalize(q.double(),dim=-1)
        values,ids=(x@source.T).topk(8,-1);weights=(100*values).softmax(-1)
        mapped=[];projected=[];diagnostics={}
        for lo in range(0,len(x),32):
            sl=slice(lo,lo+32);a=source[ids[sl]];b=target[ids[sl]];w=weights[sl]
            y,yp,d=local_transport(x[sl],a,b,w)
            mapped.append(y);projected.append(yp)
            for key,value in d.items():diagnostics.setdefault(key,[]).append(value)
        mapped=torch.cat(mapped);projected=torch.cat(projected)
        diagnostics={key:torch.cat(values) for key,values in diagnostics.items()}
        # Construction checks are independent of labels and retrieval scores.
        check=slice(0,8);a=source[ids[check]];b=target[ids[check]];w=weights[check]
        same,_,_=local_transport(x[check],a,a,w)
        backward,_,_=local_transport(mapped[check],b,a,w)
        reversed_order,_,_=local_transport(x[check],a.flip(1),b.flip(1),w.flip(1))
        identity_error=float((same-x[check]).abs().max())
        inverse_error=float((backward-x[check]).abs().max())
        order_error=float((reversed_order-mapped[check]).abs().max())
        assert max(identity_error,inverse_error,order_error)<1e-8,(identity_error,inverse_error,order_error)
        text_mix=(target[ids]*weights[:,:,None]).sum(1)
        outputs={'native_posterior':reference(q),'raw_image':x,'raw_text_mix':normalize(text_mix,dim=-1),
            'global_text_rotation':normalize(x@global_rotation,dim=-1),
            'top1_text_rotation':normalize(one_anchor_transport(x,source[ids[:,0]],target[ids[:,0]]),dim=-1),
            'local_text_rotation':normalize(mapped,dim=-1),
            'local_projection_only':normalize(projected,dim=-1)}
        # Diagnostic labels are read only after all inference representations exist.
        groups=sample['groups'];rows=[];saved={}
        for name,z in outputs.items():
            ap,pr,mk,pk=metric(z.float(),g,ql,gl,split)
            saved[name]=dict(ap=ap,precision=pr)
            delta=ap-saved['native_posterior']['ap']
            row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,
                delta_native=float(delta.mean()),paired_query_se=float(delta.std()/len(delta)**.5),
                groups={k:dict(count=int(m.sum()),mAP=float(ap[m].mean()),delta_native=float(delta[m].mean())) for k,m in groups.items()})
            rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
        report=dict(split=split,sampled_queries=len(x),gallery=len(g),full_benchmark=False,diagnostic_only=True,results=rows,
            geometry={k:dict(mean=float(v.mean()),max=float(v.max())) for k,v in diagnostics.items()},
            checks=dict(identity_error=identity_error,inverse_error=inverse_error,anchor_order_error=order_error),
            coverage=coverage,protocol=protocol(),training=False,gradients=False,augmentation=False,ensemble=False,
            labels_input_to_method=False,gallery_input_to_method=False,parameters_selected_on_unseen=False,seconds=time.time()-start)
        (O/(split+'.json')).write_text(json.dumps(report,indent=2))
        torch.save(dict(results=saved,indices=ix,paths=sample['paths'],diagnostics={k:v.cpu() for k,v in diagnostics.items()},
            ids=ids.cpu(),weights=weights.cpu(),mapped=mapped.cpu(),projected=projected.cpu()),O/(split+'-evidence.pt'))
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
