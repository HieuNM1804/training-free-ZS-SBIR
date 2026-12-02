"""Two declared semantic scopes, evaluated separately with unchanged output geometry."""
from pathlib import Path
import hashlib, json, os, re, sys, time
import torch
from torch.nn.functional import normalize
from tokenizers.models import BPE

P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'semantic-scope-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics


def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    O.mkdir(exist_ok=True);cfg=json.loads((Path(__file__).parent/'experiment.json').read_text());words=json.loads((B/'words.json').read_text())
    vocab=json.loads((P/'vocab.json').read_text());merges=[tuple(s.split()) for s in (P/'merges.txt').read_text().splitlines()[1:] if s]
    bpe=BPE(vocab,merges,end_of_word_suffix='</w>')
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    banks={}
    for name,template in cfg['templates'].items():
        ids=torch.zeros(len(words),77,dtype=torch.long)
        for i,w in enumerate(words):
            text=template.format(word=w).lower();parts=re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",text)
            seq=[49406]+[t.id for part in parts for t in bpe.tokenize(part)]+[49407]
            assert len(seq)<=77;ids[i,:len(seq)]=torch.tensor(seq)
        banks[name]=torch.cat([normalize(model.encode_text(x.cuda()).float(),dim=-1) for x in ids.split(128)])
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    text_error=float((banks['native']-raw['source']).abs().max());assert text_error<1e-6,text_error
    banks['native']=raw['source'];scale=float(model.logit_scale.exp());assert digest(model)==expected;del model
    torch.save({name:t.cpu() for name,t in banks.items()},O/'banks.pt')
    construction=dict(parameter_sha256=expected,native_text_error=text_error,templates=cfg['templates'],scale=scale,words_sha256=hashlib.sha256((B/'words.json').read_bytes()).hexdigest(),training=False,gradients=False)
    (O/'construction.json').write_text(json.dumps(construction,indent=2));print('BUILT',construction,flush=True)
    constants=torch.load(B/'constants.pt',weights_only=True,map_location='cuda');metric=per_query_metrics()
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        q,g,ql,gl,coverage=load_split(split);sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
        ix=sample['indices'];q=q[ix];ql=ql[ix];groups=sample['groups'];paths=sample['paths']
        canon=lambda x:re.sub('[^a-z0-9]','',x.lower());lookup={canon(w):i for i,w in enumerate(words)}
        truth=torch.tensor([lookup.get(canon(Path(p).parent.name),-1) for p in paths],device='cuda');covered=truth>=0
        results=[];saved={};correct={}
        for name,bank in banks.items():
            method=NativePosterior(constants,bank,scale);output=method(q)
            ids=(normalize(q.double(),dim=-1)@bank.double().T).topk(8).indices
            top1=ids[:,0]==truth;top8=(ids==truth[:,None]).any(-1)
            correct[name]=dict(top1=top1,top8=top8)
            ap,pr,mk,pk=metric(output,g,ql,gl,split);saved[name]=dict(ap=ap,precision=pr)
            delta=ap-saved['native']['ap'];native=correct['native']
            row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_mAP=float(delta.mean()),paired_query_se=float(delta.std()/len(delta)**.5),
                top1=float(top1[covered].float().mean()),top8=float(top8[covered].float().mean()),
                recovered_missing_top8=int((covered&~native['top8']&top8).sum()),lost_top8=int((covered&native['top8']&~top8).sum()),
                groups={k:dict(count=int(m.sum()),mAP=float(ap[m].mean()),delta=float(delta[m].mean())) for k,m in groups.items()})
            results.append(row);print('RESULT',split,json.dumps(row),flush=True)
        torch.save(dict(results=saved,paths=paths,indices=ix),O/(split+'-ap.pt'))
        report=dict(split=split,sampled_queries=len(q),gallery=len(g),coverage=coverage,protocol=protocol(),full_benchmark=False,diagnostic_only=True,results=results,
            training=False,gradients=False,augmentation=False,prompt_averaging=False,ensemble=False,parameters_selected_on_unseen=False,seconds=time.time()-start)
        (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
