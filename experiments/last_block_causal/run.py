"""Run every preregistered intervention against two fixed retrieval readouts."""
from pathlib import Path
import hashlib,json,os,re,sys,time
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize

P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'last-block-causal-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split,_retrieval_metrics
from predict import load_model
from ablation_protocol import protocol
from native_posterior import NativePosterior
from readout import LastBlockCausal

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    started=time.time();official=protocol();q,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
    paths=sample['paths'];root=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    all_paths=[]
    for shard in range(4):
        names,_,_=torch.load(root/f'tu-sketch-{shard}.pt',weights_only=True)
        all_paths.extend(n for n in names if Path(n).parent.name in classes)
    lookup={n:i for i,n in enumerate(all_paths)};indices=torch.tensor([lookup[n] for n in paths])
    config=json.loads((B/'config.json').read_text());expected=config['clip_parameter_sha256']
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    assert digest(model)==expected
    reader=LastBlockCausal(model);features={name:[] for name in reader.names};errors={}
    for pixels in DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False):
        values,check=reader(pixels.cuda())
        for name in reader.names:features[name].append(values[name])
        for name,value in check.items():errors[name]=max(errors.get(name,0.),value)
    reader.close();features={name:torch.cat(values) for name,values in features.items()}
    assert torch.equal(features['native'].cpu(),sample['native'])
    assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters())
    scale=float(model.logit_scale.exp());del model
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    source=normalize(raw['source'].float(),dim=-1)
    baseline=load_model('cuda')
    posterior=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),source,scale)
    words=json.loads((B/'words.json').read_text());canon=lambda s:re.sub('[^a-z0-9]','',s.lower())
    word_lookup={canon(w):i for i,w in enumerate(words)}
    truth=torch.tensor([word_lookup.get(canon(Path(p).parent.name),-1) for p in paths],device='cuda')
    covered=truth>=0;reports=[];correct={}
    for name in reader.names:
        z=features[name];scores=z@source.T;pred=scores.argmax(-1);correct[name]=pred==truth
        c=dict(condition=name,covered_queries=int(covered.sum()),
               top1=float(correct[name][covered].float().mean()),
               top8=float((scores.topk(8).indices==truth[:,None]).any(-1)[covered].float().mean()),retrieval={})
        for readout,query_model in [('baseline',baseline),('native_posterior',posterior)]:
            query=query_model(z);ap,pr,mk,pk=_retrieval_metrics(query,g,ql[indices],gl,split)
            c['retrieval'][readout]=dict(mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk)
        c.update(fixed_wrong=int((covered&~correct['native']&correct[name]).sum()),
                 broke_correct=int((covered&correct['native']&~correct[name]).sum()))
        reports.append(c);print('CONDITION',split,json.dumps(c),flush=True)
    torch.save(dict(features={n:z.cpu() for n,z in features.items()},paths=paths,indices=indices),O/(split+'-features.pt'))
    result=dict(split=split,queries=len(paths),gallery=len(g),full_benchmark=False,diagnostic_only=True,
                official_evaluator=True,protocol=official,coverage=coverage,sample_paths_sha256=hashlib.sha256('\n'.join(paths).encode()).hexdigest(),
                results=reports,checks=errors,parameter_sha256=expected,training=False,gradients=False,augmentation=False,
                labels_input_to_encoder=False,labels_input_to_query=False,parameters_selected_on_unseen=False,seconds=time.time()-started)
    (O/(split+'.json')).write_text(json.dumps(result,indent=2));print('COMPLETE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
