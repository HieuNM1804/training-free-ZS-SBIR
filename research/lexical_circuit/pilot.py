"""Selected lexical circuit ablation on independent sketches."""
from common import *
from intervention import HeadAblation
from scoring import finish
from torch.utils.data import DataLoader
import time

@torch.inference_mode()
def main(split):
    start=time.time();m=model();before=digest(m);op=HeadAblation(m)
    selection_path=O/'selection.json';selection=json.loads(selection_path.read_text())
    selection_hash=hashlib.sha256(selection_path.read_bytes()).hexdigest()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    paths=[paths[i] for i in ix];q=q[ix];ql=ql[ix]
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    words=json.loads((P/'words.json').read_text())
    held=torch.tensor([i for i in range(601) if i not in selection['identification_word_indices']])
    wi,_=rendered_bank([words[i] for i in held]);assert len(held)==537
    conditions={'native':[],'selected':selection['selected'],'matched_random':selection['control']}
    outputs={};lexical={};checks={}
    for name,heads in conditions.items():
        op.set(heads);vectors=[]
        for x in DataLoader(Images(paths),batch_size=64,num_workers=2,pin_memory=True):
            x=x.cuda();vectors.append(torch.stack([normalize(m.encode_image(v),dim=-1) for v in (x,x.flip([-1]))],1).cpu())
        vectors=torch.cat(vectors)
        if name=='native':checks['native_cache_max_error']=(vectors-q).abs().max().item()
        outputs[name]=(100*vectors.cuda()@t.T).softmax(-1).mean(1).cpu()
        z=torch.cat([normalize(m.encode_image(x.cuda()),dim=-1) for x in wi.split(64)])
        logits=100*z@u.T
        lexical[name]=dict(top1=float((logits.argmax(1)==held.cuda()).float().mean()),mean_margin=float(margin(z,u,held.cuda()).mean()))
        print(name,'lexical',lexical[name],'seconds',time.time()-start,flush=True)
    checks.update(parameter_sha256=before,direct_attention_error=op.max_error,selection_sha256=selection_hash,seconds_encoding=time.time()-start)
    op.close();check_frozen(m,before)
    assert hashlib.sha256(selection_path.read_bytes()).hexdigest()==selection_hash
    finish(split,ix,ql,gl,q,g,t,u,outputs,checks,lexical,selection)

if __name__=='__main__':main(sys.argv[1])
