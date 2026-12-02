"""Soft token input diagnostics with unchanged native concept support and weights."""
from pathlib import Path
import hashlib,json,os,re,sys,time
import torch
from torch.nn.functional import normalize
from tokenizers.models import BPE
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'soft-text-input-v1'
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
    O.mkdir(exist_ok=True);words=json.loads((B/'words.json').read_text())
    vocab=json.loads((P/'vocab.json').read_text());merges=[tuple(s.split()) for s in (P/'merges.txt').read_text().splitlines()[1:] if s]
    bpe=BPE(vocab,merges,end_of_word_suffix='</w>')
    ids=torch.zeros(len(words),77,dtype=torch.long)
    for i,w in enumerate(words):
        parts=re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",'a photo of a '+w.lower()+'.')
        seq=[49406]+[t.id for part in parts for t in bpe.tokenize(part)]+[49407];assert len(seq)<=77
        ids[i,:len(seq)]=torch.tensor(seq)
    ids=ids.cuda();ends=ids.argmax(-1)
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    token_embeddings=model.token_embedding(ids)
    eos=torch.nn.functional.one_hot(ends,num_classes=77).float()
    def encode_soft(inputs,end_weights):
        h=inputs+model.positional_embedding
        h=model.transformer(h.permute(1,0,2)).permute(1,0,2)
        h=model.ln_final(h)@model.text_projection
        return normalize((h*end_weights[:,:,None]).sum(1),dim=-1)
    native_text=torch.cat([normalize(model.encode_text(x),dim=-1) for x in ids.split(128)])
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    bank_error=float((native_text-raw['target']).abs().max());assert bank_error<1e-6,bank_error
    point_error=0.
    for lo in range(0,len(ids),64):
        z=encode_soft(token_embeddings[lo:lo+64],eos[lo:lo+64])
        point_error=max(point_error,float((z-native_text[lo:lo+64]).abs().max()))
    assert point_error<1e-6,point_error
    scale=float(model.logit_scale.exp());mean=raw['target'].double().mean(0)
    reference=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),raw['source'],scale)
    construction=dict(parameter_sha256=expected,native_text_error=bank_error,point_mass_error=point_error,logit_scale=scale,
        tokenizer_hashes={name:hashlib.sha256((P/name).read_bytes()).hexdigest() for name in ['vocab.json','merges.txt']},words_sha256=hashlib.sha256((B/'words.json').read_bytes()).hexdigest())
    (O/'construction.json').write_text(json.dumps(construction,indent=2));print('CONSTRUCTION',construction,flush=True)
    metric=per_query_metrics()
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        q,g,ql,gl,coverage=load_split(split);sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
        ix=sample['indices'];q=q[ix];ql=ql[ix]
        values,top=(normalize(q.double(),dim=-1)@raw['source'].double().T).topk(8,-1);p=(scale*values).softmax(-1)
        barycenter=(raw['target'].double()[top]*p[:,:,None]).sum(1)
        soft=[]
        for lo in range(0,len(q),64):
            w=p[lo:lo+64].float();selected=top[lo:lo+64]
            x=(token_embeddings[selected]*w[:,:,None,None]).sum(1)
            e=(eos[selected]*w[:,:,None]).sum(1)
            assert float((e.sum(-1)-1).abs().max())<2e-6
            soft.append(encode_soft(x,e))
        soft=torch.cat(soft).double()
        outputs={'native_posterior':reference(q),'raw_output_mix':normalize(barycenter,dim=-1),
                 'centered_output_mix':normalize(barycenter-mean,dim=-1),'raw_input_mix':soft,
                 'centered_input_mix':normalize(soft-mean,dim=-1)}
        # No new labels enter the representation construction above.
        same=(ends[top]==ends[top[:,:1]]).all(-1).cpu();groups=dict(sample['groups'],same_eot_position=same,mixed_eot_positions=~same)
        results=[];saved={}
        for name,z in outputs.items():
            ap,pr,mk,pk=metric(z.float(),g,ql,gl,split);saved[name]=dict(ap=ap,precision=pr)
            delta=ap-saved['native_posterior']['ap']
            row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),
                     groups={k:dict(count=int(m.sum()),mAP=float(ap[m].mean()) if m.any() else None) for k,m in groups.items()})
            results.append(row);print('RESULT',split,json.dumps(row),flush=True)
        torch.save(dict(results=saved,paths=sample['paths'],indices=ix,soft_features=soft.cpu(),posterior=p.cpu(),ids=top.cpu()),O/(split+'-evidence.pt'))
        report=dict(split=split,sampled_queries=len(q),gallery=len(g),full_benchmark=False,diagnostic_only=True,results=results,coverage=coverage,protocol=protocol(),
                    training=False,gradients=False,optimization_of_inputs=False,augmentation=False,ensemble=False,parameters_selected_on_unseen=False,seconds=time.time()-start)
        (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters())
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
