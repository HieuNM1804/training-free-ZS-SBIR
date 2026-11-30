from pathlib import Path
import sys,json,re,hashlib,time
import torch
from torch.nn.functional import normalize
from nltk.corpus import wordnet as wn
P=Path('/kaggle/working/clip-rank');O=P/'lexical-centroid-control'
sys.path[:0]=[str(P/'residual-evidence-audit'),str(P/'runtime-recovery'),str(P/'two-mechanism-feasibility')]
from native_clip import build_model
from prompts import OfflineTokenizer
from pilot import digest

def tokenize(texts,tok):
    ids=torch.zeros(len(texts),77,dtype=torch.long);cut=0
    for i,text in enumerate(texts):
        parts=re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",text.lower())
        seq=[x.id for part in parts for x in tok.bpe.tokenize(part)]
        cut+=len(seq)>75;seq=[49406]+seq[:75]+[49407]
        ids[i,:len(seq)]=torch.tensor(seq)
    return ids,cut

@torch.inference_mode()
def main(kind):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    corpus=set();excluded=0;count=0
    for s in wn.all_synsets(wn.NOUN):
        count+=1;name=s.lemmas()[0].name().replace('_',' ')
        text=name if kind=='name' else name+': '+s.definition()
        text=' '.join(text.lower().split())
        if text and text.isascii():corpus.add(text)
        else:excluded+=1
    texts=sorted(corpus);tok=OfflineTokenizer(P)
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);out=[];truncated=0
    for i in range(0,len(texts),256):
        tokens,n=tokenize(texts[i:i+256],tok);truncated+=n
        out.append(normalize(model.encode_text(tokens.cuda()),dim=-1).cpu())
        if i%4096==0:print(kind,i,len(texts),flush=True)
    bank=torch.cat(out);after=digest(model)
    words=json.loads((P/'words.json').read_text())[:32]
    ts=['a drawing of a '+w+'.' for w in words]
    ids,_=tokenize(ts,tok);assert torch.equal(ids,tok(ts))
    reference=torch.load(P/'drawing.pt',weights_only=True)[:32]
    error=float((normalize(model.encode_text(ids.cuda()),dim=-1).cpu()-reference).abs().max())
    assert error<1e-5 and before==after
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    torch.save(dict(bank=bank,texts=texts),O/(kind+'-bank.pt'))
    report=dict(kind=kind,synsets=count,entries=len(texts),excluded=excluded,truncated=truncated,corpus_sha256=hashlib.sha256(json.dumps(texts).encode()).hexdigest(),parameter_hash_before=before,parameter_hash_after=after,reference_error=error,seconds=time.time()-start)
    (O/(kind+'-encode.json')).write_text(json.dumps(report,indent=2));print('DONE',report,flush=True)

if __name__=='__main__':main(sys.argv[1])
