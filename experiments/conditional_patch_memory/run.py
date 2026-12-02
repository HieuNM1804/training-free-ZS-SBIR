"""All-gallery diagnostic of pair-conditioned text-query construction."""
from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.nn.functional import normalize,cosine_similarity
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'conditional-patch-memory-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from original_data import load_split
from image_data import Images
from predict import load_model
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from score_metrics import score_metrics
from ablation_protocol import protocol
from memory_reader import ConditionalMemory


def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def take(data,index):return {k:v[index] for k,v in data.items()}


class FixedTextSynthesis:
    def __init__(self,base,source,original):
        self.source=normalize(source.double(),dim=-1)
        def geometry(v):return ((v@base.output_basis)*base.output_scale)@base.output_basis.T
        self.target=geometry(.9*8*base.target)
        x=normalize(original.double(),dim=-1)
        x=normalize(x-(x@base.domain)@base.domain.T,dim=-1)
        x=normalize(x-(x@base.common)@base.common.T,dim=-1)
        x=normalize((x@base.input_basis)*base.input_scale,dim=-1)
        self.transport=geometry(.1*((x@base.rotation_left)@base.rotation_right))

    @torch.inference_mode()
    def __call__(self,feature,index):
        values,ids=(normalize(feature.double(),dim=-1)@self.source.T).topk(8,-1)
        p=(100*values).softmax(-1)
        out=(p[...,None]*self.target[ids]).sum(-2)
        transport=self.transport[index]
        if out.ndim==3:transport=transport[:,None]
        return normalize(out+transport,dim=-1).float()


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    q,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    ix=sample['indices'];paths=sample['paths'];q=q[ix];ql=ql[ix];n=len(q)
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    base=load_model('cuda');synthesis=FixedTextSynthesis(base,raw['source'],q)
    reference=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),raw['source'],100.)(q)
    native_error=float((synthesis(q,slice(None))-reference).abs().max());assert native_error<1e-6,native_error
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    root=P/('tuberlin' if split=='tuberlin' else 'sketchy');gallery_paths=[]
    for shard in range(4):
        names,_,extra=torch.load(root/f'tu-photo-{shard}.pt',weights_only=True);assert extra is None
        gallery_paths.extend(name for name in names if Path(name).parent.name in classes)
    assert len(gallery_paths)==len(g)
    assert hashlib.sha256('\n'.join(gallery_paths).encode()).hexdigest()==coverage['photo']['path_sha256']
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    reader=ConditionalMemory(model);stored=[];errors=dict(native_query=native_error,self_memory=0.,pair_self=0.,photo_cache=0.,chunk=0.)
    for pixels in DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False):
        value,err=reader.encode(pixels.cuda());stored.append(value);errors['self_memory']=max(errors['self_memory'],err)
    sketches={k:torch.cat([v[k] for v in stored]) for k in stored[0]};del stored
    old=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
    assert paths==old['paths'] and torch.equal(sketches['native'].cpu(),old['native'])
    for i in range(4):
        own=take(sketches,slice(i,i+1));replay=reader.read(own,own)
        errors['pair_self']=max(errors['pair_self'],float((replay[0,0]-own['native'][0]).abs().max()))
    assert errors['pair_self']<2e-6,errors
    conditions=['sketch_conditioned_memory','donor_attention_control']
    scores={name:torch.empty(n,len(g)) for name in conditions}
    for batch,pixels in enumerate(DataLoader(Images(gallery_paths),batch_size=32,num_workers=2,shuffle=False)):
        lo=batch*32;hi=lo+len(pixels);photo,err=reader.encode(pixels.cuda())
        errors['self_memory']=max(errors['self_memory'],err)
        errors['photo_cache']=max(errors['photo_cache'],float((photo['native']-g[lo:hi]).abs().max()))
        assert errors['photo_cache']<1e-5,errors
        for begin in range(0,n,32):
            end=min(begin+32,n);part=take(sketches,slice(begin,end))
            for name in conditions:
                donor=name=='donor_attention_control'
                feature=reader.read(part,photo,donor_control=donor)
                query=synthesis(feature,slice(begin,end))
                value=cosine_similarity(query,g[lo:hi][None],dim=-1)
                scores[name][begin:end,lo:hi]=value.cpu()
                if batch==0 and begin==0:
                    # Removing unrelated candidates and changing pair chunk size changes no formula.
                    single=reader.read(take(part,slice(0,1)),take(photo,slice(0,1)),donor_control=donor)
                    one=cosine_similarity(synthesis(single,slice(0,1))[0,0],g[0],dim=-1)
                    errors['chunk']=max(errors['chunk'],float((one-value[0,0]).abs()))
                    assert errors['chunk']<2e-5,errors
        if batch%64==0:print('GALLERY',split,hi,len(g),round(time.time()-start,1),errors,flush=True)
    reader.close();assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert not torch.is_grad_enabled();del model,reader,sketches
    # Inference is complete. Labels are used below for official retrieval evaluation only.
    metric=per_query_metrics();precomputed=score_metrics();ap,pr,mk,pk=metric(reference,g,ql,gl,split)
    native_ap=ap;saved={'native_posterior':dict(ap=ap,precision=pr)}
    direct=torch.stack([cosine_similarity(z[None],g).cpu() for z in reference[:8]])
    test=precomputed(direct,g,ql[:8],gl,split);assert torch.equal(test[0],ap[:8]) and torch.equal(test[1],pr[:8])
    rows=[dict(condition='native_posterior',mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=0.)]
    for name,value in scores.items():
        assert torch.isfinite(value).all() and float(value.abs().max())<1.00001
        ap,pr,mk,pk=precomputed(value,g,ql,gl,split);delta=ap-native_ap;saved[name]=dict(ap=ap,precision=pr)
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),paired_query_se=float(delta.std()/n**.5),
                 groups={k:dict(count=int(m.sum()),mAP=float(ap[m].mean()),delta=float(delta[m].mean())) for k,m in sample['groups'].items()})
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    a=scores[conditions[0]].double();b=scores[conditions[1]].double()
    score_difference=float((a-b).abs().mean());a=a-a.mean();b=b-b.mean();score_correlation=float((a*b).sum()/(a.norm()*b.norm()))
    torch.save(dict(results=saved,paths=paths,indices=ix,gallery_paths=gallery_paths),O/(split+'-evidence.pt'))
    report=dict(split=split,sampled_queries=n,gallery=len(g),full_benchmark=False,diagnostic_only=True,results=rows,
                errors=errors,score_control_mean_absolute_difference=score_difference,score_control_correlation=score_correlation,
                protocol=protocol(),coverage=coverage,parameter_sha256=expected,official_metric_adapter_exact=True,
                training=False,gradients=False,augmentation=False,ensemble=False,labels_input_to_method=False,
                gallery_population_statistics=False,parameters_selected_on_unseen=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)


if __name__=='__main__':main(sys.argv[1])
