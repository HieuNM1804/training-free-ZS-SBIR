"""Read-only norm diagnostics; no new retrieval scores or fitted inference rule."""
from pathlib import Path
import hashlib,json,os,re,sys,time
import numpy as np
import torch
from scipy.stats import pearsonr,rankdata,spearmanr
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'semantic-norm-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
sys.path.append(str(P/'caption-counterfactual-source'))
from native_clip import build_model
from caption_encoder import CaptionEncoder,digest
from ablation_protocol import protocol
from norm_data import gallery_paths


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(x):return float(x.double().mean()) if x.numel() else None


def correlation(x,y):
    a,b=x.double().numpy(),y.double().numpy()
    a,b=a-a.mean(),b-b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    if den<1e-20:return None
    value=float(np.dot(a,b)/den);reference=float(pearsonr(a,b).statistic)
    assert abs(value-reference)<1e-12
    rank=float(spearmanr(a,b).statistic)
    return dict(pearson=value,spearman=rank,count=len(a))


def within_class(x,labels):
    y=x.double().clone()
    for label in labels.unique():
        mask=labels==label;y[mask]-=y[mask].mean()
    return y


def associations(x,y,labels):
    # Class demeaning and rank demeaning are evaluation diagnostics only.
    a,b=within_class(x,labels),within_class(y,labels)
    ra=torch.tensor(rankdata(x.double().numpy()));rb=torch.tensor(rankdata(y.double().numpy()))
    ranked=correlation(within_class(ra,labels),within_class(rb,labels))
    return dict(overall=correlation(x,y),within_class=correlation(a,b),
                class_partial_spearman=None if ranked is None else ranked['pearson'])


@torch.inference_mode()
def signals(hidden,projector,reference,text):
    values={};selections=[];error=0.
    for lo in range(0,len(hidden),512):
        h=hidden[lo:lo+512].double().cuda();z=h@projector
        native=normalize(reference[lo:lo+len(h)].double().cuda(),dim=-1)
        error=max(error,float((normalize(z,dim=-1)-native).abs().max()))
        scores=native@text.double().T;top,ids=scores.topk(8,-1)
        probabilities=(100*scores).softmax(-1)
        row=dict(norm=z.norm(dim=-1),hidden_norm=h.norm(dim=-1),
                 entropy=-(probabilities*probabilities.clamp_min(1e-300).log()).sum(-1),
                 top_probability=probabilities.max(-1).values,margin=top[:,0]-top[:,1])
        for k,v in row.items():values.setdefault(k,[]).append(v.cpu())
        selections.append(ids.cpu())
    assert error<3e-6,error
    return {k:torch.cat(v) for k,v in values.items()},torch.cat(selections),error


@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    O.mkdir(exist_ok=True)
    dependencies=json.loads((Path(__file__).parent/'dependencies.json').read_text())
    for relative,expected in dependencies.items():assert sha(P/relative)==expected,relative
    config=json.loads((B/'config.json').read_text())
    for name in ['raw-text-bank.pt','words.json']:assert sha(B/name)==config['assets'][name]
    words=json.loads((B/'words.json').read_text());bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    assert digest(model)==config['clip_parameter_sha256']
    encoder=CaptionEncoder(model);text_values={};checks={}
    for role,prompt in [('source','a sketch of a '),('target','a photo of a ')]:
        tokens=encoder.tokens([prompt+w+'.' for w in words]).cuda();raw=[]
        for ids in tokens.split(128):raw.append(model.encode_text(ids).float())
        raw=torch.cat(raw);unit=normalize(raw,dim=-1)
        checks[role+'_text_replay']=float((unit-bank[role]).abs().max())
        assert checks[role+'_text_replay']<3e-6
        # Formula-level control: per-vector coordinate std cancels global scale.
        def boxcox(z):
            z=z.double().abs();z=z/z.std(-1,keepdim=True,unbiased=False)
            return (2*((1+z).sqrt()-1)).mean(-1)
        checks[role+'_boxcox_scale_identity']=float((boxcox(raw)-boxcox(17*raw.double())).abs().max())
        assert checks[role+'_boxcox_scale_identity']<1e-12
        text_values[role]=dict(norm=raw.double().norm(dim=-1).cpu(),length=(tokens.argmax(-1)-1).cpu())
    assert encoder.truncated==0 and digest(model)==config['clip_parameter_sha256']
    assert not torch.is_grad_enabled() and all(not p.requires_grad and p.grad is None for p in model.parameters())
    projector=model.visual.proj.detach().double().clone();del encoder,model
    canon=lambda s:re.sub('[^a-z0-9]','',s.lower());lookup={canon(w):i for i,w in enumerate(words)}
    summaries={};artifacts={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        old=P/'projection-completion-v1';prior=json.loads((old/(split+'.json')).read_text())
        raw_path=old/(split+'-raw.pt');assert sha(raw_path)==prior['raw_remote']['sha256']
        raw=torch.load(raw_path,weights_only=True,map_location='cpu');assert torch.equal(raw['projector'].cuda(),projector)
        cached=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True,map_location='cpu')
        gp,gn=gallery_paths(split);assert gp==raw['gallery_paths'] and cached['paths']==raw['query_paths']
        results={};sample_report={}
        # Every signal/prediction is computed from unchanged images and public text.
        for role,hidden,reference,paths,text_role in [('sketch',raw['query_hidden'],cached['native'],cached['paths'],'source'),
                                                     ('photo',raw['gallery_hidden'],gn,gp,'target')]:
            obs,ids,error=signals(hidden,projector,reference,bank[text_role])
            results[role]=dict(signals=obs,ids=ids,paths=paths,replay_error=error)
        # All labels and previous AP are used below for descriptive diagnostics only.
        old_ap=torch.load(old/(split+'-evidence.pt'),weights_only=True,map_location='cpu')
        assert old_ap['paths']==cached['paths']
        old_norm=old_ap['statistics']['original_projected_norm']
        norm_error=float((results['sketch']['signals']['norm']-old_norm).abs().max())
        assert norm_error<1e-12,norm_error
        for role,result in results.items():
            names=[Path(p).parent.name for p in result['paths']]
            classes={c:i for i,c in enumerate(sorted(set(names)))};labels=torch.tensor([classes[c] for c in names])
            truth=torch.tensor([lookup.get(canon(c),-1) for c in names]);covered=truth>=0
            correct=result['ids'][:,0]==truth;top8=(result['ids']==truth[:,None]).any(-1)
            obs=result['signals'];relationships={}
            for x in ['norm','hidden_norm']:
                relationships[x]={y:associations(obs[x],obs[y],labels) for y in ['entropy','top_probability','margin']}
                relationships[x]['correctness']=associations(obs[x][covered],correct[covered].double(),labels[covered])
                if role=='sketch':
                    ap=old_ap['results']['native_posterior512']['ap']
                    relationships[x]['retrieval_ap']=associations(obs[x],ap,labels)
            bins=[]
            for ix in torch.tensor_split(obs['norm'].argsort(stable=True),4):
                ic=ix[covered[ix]];cs=labels[ic].unique()
                bins.append(dict(count=len(ix),norm=mean(obs['norm'][ix]),entropy=mean(obs['entropy'][ix]),
                    covered=len(ic),top1=mean(correct[ic]),top8=mean(top8[ic]),
                    class_macro_top1=mean(torch.stack([correct[ic][labels[ic]==c].double().mean() for c in cs])),
                    covered_classes=len(cs)))
            sample_report[role]=dict(images=len(labels),covered=int(covered.sum()),replay_error=result['replay_error'],
                signals={k:dict(mean=mean(v),std=float(v.std()),min=float(v.min()),max=float(v.max())) for k,v in obs.items()},
                top1=mean(correct[covered]),top8=mean(top8[covered]),associations=relationships,norm_quartiles=bins)
            result.update(labels=labels,truth=truth,correct=correct,top8=top8)
        summaries[split]=dict(domains=sample_report,input_hidden_sha256=sha(raw_path),
                             archived_query_norm_max_error=norm_error,full_benchmark=False)
        artifact=O/(split+'-evidence.pt');torch.save(results,artifact);artifacts[artifact.name]=sha(artifact)
        print('RESULT',split,json.dumps({role:sample_report[role]['associations']['norm'] for role in ['sketch','photo']}),flush=True)
    structure=json.loads((Path(__file__).parent/'structure.json').read_text())
    assert structure['words']==words
    # Direct public IsA edges, with Part relations excluded by the archived builder.
    edges=structure.get('edges');assert edges is not None
    edges=torch.tensor(edges,dtype=torch.long)
    text_report={}
    for role,obs in text_values.items():
        norm=obs['norm'];delta=norm[edges[:,0]]-norm[edges[:,1]]
        text_report[role]=dict(norm_mean=mean(norm),norm_std=float(norm.std()),length_correlation=correlation(norm,obs['length']),
             edges=len(edges),parent_minus_child_mean=mean(delta),parent_larger_fraction=mean(delta>0))
    torch.save(dict(words=words,values=text_values,edges=edges),O/'text-evidence.pt')
    output=dict(id='semantic-norm-v1',diagnostic_only=True,inference_changed=False,full_benchmark=False,
        results=summaries,text=text_report,checks=checks,parameter_sha256=config['clip_parameter_sha256'],parameters_unchanged=True,
        artifacts=artifacts,source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
        dependencies=dependencies,protocol=protocol(),training=False,gradients=False,augmentation=False,ensemble=False,seconds=time.time()-start)
    (O/'summary.json').write_text(json.dumps(output,indent=2));print('TEXT',json.dumps(text_report),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
