"""Frozen text-path intervention: single mechanism, two Kaggle GPUs."""
from pathlib import Path
import sys,json,time,hashlib
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'target-mediated-context';D=P/'dualprompt-sbir-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'runtime-recovery')]
from data import load,evaluate,summary
from native_clip import build_model
from prompts import OfflineTokenizer
from reader import prepare,states,mediate

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    assert P.is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    selection=torch.load(D/(split+'.pt'),weights_only=True)['selected'];q=q[selection].cuda();ql=ql[selection];g=g.cuda()
    words=json.loads((P/'words.json').read_text());records=json.loads((D/(split+'-prompts.json')).read_text())
    contexts=records['photo']['contexts'];perm=torch.randperm(len(words),generator=torch.Generator().manual_seed(137)).tolist()
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);tokenizer=OfflineTokenizer(P)
    bank={name:{} for name in ('baseline','contextual','carrier','mediated','permuted','additive')}
    checks={'same_prompt':0.,'native_reader':0.,'singleton':0.,'empty_context':0.}
    for role in ('drawing','photo'):
        base=torch.load(P/(role+'.pt'),weights_only=True).cuda();bank['baseline'][role]=base
        ids,neutral,mask,kept=prepare(tokenizer,words,contexts,role)
        shuffled,neutral2,mask2,_=prepare(tokenizer,words,[contexts[i] for i in perm],role)
        assert torch.equal(neutral,neutral2) and torch.equal(mask,mask2)
        outputs={n:[] for n in ('contextual','carrier','mediated','permuted')}
        for lo in range(0,len(words),64):
            hi=lo+64;i=ids[lo:hi];n=neutral[lo:hi];m=mask[:,lo:hi]
            donor,full=states(model,i);reference,empty=states(model,n)
            mediated=mediate(model,n,donor,m)
            checks['same_prompt']=max(checks['same_prompt'],float((mediate(model,n,reference,m)-empty).abs().max()))
            checks['native_reader']=max(checks['native_reader'],float((full-normalize(model.encode_text(i).float(),dim=1)).abs().max()))
            # Identity when donor contains no context, and a singleton/batch intervention check.
            empty_rows=torch.tensor([not x for x in kept[lo:hi]],device='cuda')
            if empty_rows.any():checks['empty_context']=max(checks['empty_context'],float((mediated[empty_rows]-empty[empty_rows]).abs().max()))
            if lo==0:
                single,_=states(model,i[:1]);ys=mediate(model,n[:1],single,m[:,:1])
                checks['singleton']=max(checks['singleton'],float((ys-mediated[:1]).abs().max()))
            shuffle_states,_=states(model,shuffled[lo:hi])
            for name,value in [('contextual',full),('carrier',empty),('mediated',mediated),('permuted',mediate(model,n,shuffle_states,m))]:outputs[name].append(value)
        for name in outputs:bank[name][role]=torch.cat(outputs[name])
        # Same strong additive control as the preceding study, without new tuning.
        added=torch.stack([normalize(base[[i]+ctx].sum(0),dim=0) for i,ctx in enumerate(records[role]['contexts'])])
        bank['additive'][role]=(base+added)/2
    assert max(checks.values())<5e-6,checks
    after=digest(model);assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters())
    del model;torch.cuda.empty_cache()
    result={};saved={'selected':selection,'query_labels':ql,'gallery_labels':gl,'banks':{n:{r:t.cpu() for r,t in b.items()} for n,b in bank.items()}}
    baseline=None
    for name,b in bank.items():
        qp=(100*q@b['drawing'].T).softmax(-1).mean(1);gp=(100*g@b['photo'].T).softmax(-1)
        ap,precision=evaluate(qp,gp,ql,gl,split);result[name]=summary(ap,precision,baseline)
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if baseline is None:baseline=ap
        print(name,json.dumps(result[name]),flush=True)
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=result,checks=checks,parameters_before=before,parameters_after=after,gradients=False,training=False,
        queries=len(q),gallery=len(g),seconds=time.time()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reader_sha256=hashlib.sha256((O/'reader.py').read_bytes()).hexdigest(),selected_paths=[paths[i] for i in selection.tolist()])
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
