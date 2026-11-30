"""Gallery-co-report adaptation of DualPrompt, explicitly low novelty."""
from pathlib import Path
import sys,json,time,hashlib
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'dualprompt-sbir-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'runtime-recovery')]
from data import load,evaluate,summary
from native_clip import build_model
from prompts import OfflineTokenizer

def digest_model(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def context_lists(gallery,bank):
    ids=(gallery@bank.T).topk(4,dim=-1).indices
    binary=torch.zeros(len(gallery),len(bank),device=gallery.device)
    binary.scatter_(1,ids,1)
    joint=binary.T@binary
    c=joint/binary.sum(0).clamp_min(1)[:,None]
    c.fill_diagonal_(0)
    values,ids=c.topk(4,dim=1)
    return [idx[val>.2].tolist() for idx,val in zip(ids,values)],c

def texts_and_tokens(words,contexts,template,tokenizer):
    sentences=[];kept=[]
    for i,context in enumerate(contexts):
        context=list(context)
        while True:
            sentence=template.format(words[i])
            if context:sentence=sentence[:-1]+' often including '+', '.join('a '+words[j] for j in context)+'.'
            try:tokenizer([sentence]);break
            except AssertionError:
                assert context
                context.pop()
        sentences.append(sentence);kept.append(context)
    return sentences,tokenizer(sentences).cuda(),kept

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    # Both workers' completion records certify all cache files are complete.
    while not all((P/'runtime-recovery'/f'worker-{i}.json').is_file() for i in (0,1)):time.sleep(2)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    selected=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    q=q[selected].cuda();ql=ql[selected];g=g.cuda()
    words=json.loads((P/'words.json').read_text());tokenizer=OfflineTokenizer(P)
    banks={role:torch.load(P/(role+'.pt'),weights_only=True).cuda() for role in ('drawing','photo')}
    contexts,c=context_lists(g,banks['photo'])
    perm=torch.randperm(len(words),generator=torch.Generator().manual_seed(137)).tolist()
    shuffled=[contexts[j] for j in perm]
    ck='/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt'
    jit=torch.jit.load(ck,map_location='cpu');model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest_model(model)
    corr={};null={};additive={};text_records={}
    for role,template in [('drawing','a drawing of a {}.'),('photo','a photo of the {}.')]:
        sentences,tokens,kept=texts_and_tokens(words,contexts,template,tokenizer)
        shuffled_sentences,shuffled_tokens,_=texts_and_tokens(words,shuffled,template,tokenizer)
        corr[role]=torch.cat([normalize(model.encode_text(b).float(),dim=-1) for b in tokens.split(128)])
        null[role]=torch.cat([normalize(model.encode_text(b).float(),dim=-1) for b in shuffled_tokens.split(128)])
        additive[role]=torch.stack([normalize(banks[role][[i]+context].sum(0),dim=0) for i,context in enumerate(kept)])
        text_records[role]=dict(correlative=sentences,shuffled=shuffled_sentences,contexts=kept)
    after=digest_model(model)
    assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters())
    del model;torch.cuda.empty_cache()
    arms={'baseline':banks,'dualprompt_core':{r:(banks[r]+corr[r])/2 for r in banks},
          'correlative_only':corr,'permuted_context':{r:(banks[r]+null[r])/2 for r in banks},
          'additive_context':{r:(banks[r]+additive[r])/2 for r in banks}}
    tensors={'selected':selected,'query_labels':ql,'gallery_labels':gl,'correlation':c.cpu()}
    reports={};base=None
    for name,bank in arms.items():
        qp=(100*q@bank['drawing'].T).softmax(-1).mean(1)
        gp=(100*g@bank['photo'].T).softmax(-1)
        ap,precision=evaluate(qp,gp,ql,gl,split)
        reports[name]=summary(ap,precision,base)
        tensors[name+'_ap']=ap;tensors[name+'_precision']=precision
        if name=='baseline':base=ap
        print(name,json.dumps(reports[name]),flush=True)
    metadata=dict(split=split,queries=len(q),gallery=len(g),novelty='low; prior-art-inspired control',
        reports=reports,contexts_nonempty=sum(bool(v) for v in contexts),mean_context_size=sum(map(len,contexts))/len(contexts),
        selected_paths=[paths[i] for i in selected.tolist()],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        parameters_before=before,parameters_after=after,gradients=False,training=False,seconds=time.time()-start,
        photo_bank_sha256=hashlib.sha256((P/'photo.pt').read_bytes()).hexdigest(),
        drawing_bank_sha256=hashlib.sha256((P/'drawing.pt').read_bytes()).hexdigest())
    torch.save(tensors,O/(split+'.pt'))
    (O/(split+'-prompts.json')).write_text(json.dumps(text_records,indent=2))
    (O/(split+'.json')).write_text(json.dumps(metadata,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
