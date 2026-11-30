from pathlib import Path
import sys,json,gzip
import torch
from clip_tokenizer import SimpleTokenizer
P=Path('/kaggle/working/clip-rank')
sys.path.insert(0,str(P/'residual-evidence-audit'))
from native_clip import build_model

@torch.inference_mode()
def encode(texts):
    archive=P/'generative-semantic-diagnosis/clip-merges.txt.gz'
    with gzip.open(archive,'wb') as f:f.write((P/'merges.txt').read_bytes())
    tokenizer=SimpleTokenizer(str(archive))
    assert tokenizer.encoder==json.loads((P/'vocab.json').read_text())
    sequences=[[49406]+tokenizer.encode(t)+[49407] for t in texts]
    truncated=[len(x)>77 for x in sequences]
    ids=torch.zeros(len(texts),77,dtype=torch.long)
    for i,sequence in enumerate(sequences):
        sequence=sequence[:77];sequence[-1]=49407
        ids[i,:len(sequence)]=torch.tensor(sequence)
    checkpoint=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')
    model=build_model(torch.jit.load(str(checkpoint),map_location='cpu').state_dict()).float().cuda().eval().requires_grad_(False)
    from caption import fingerprint
    before=fingerprint(model)
    features=torch.cat([model.encode_text(b.cuda()).float().cpu() for b in ids.split(64)])
    features=torch.nn.functional.normalize(features,dim=1)
    after=fingerprint(model)
    assert before==after and all(p.grad is None for p in model.parameters())
    assert torch.isfinite(features).all()
    return features,dict(truncated=truncated,token_counts=[len(s) for s in sequences],parameter_hash_before=before,parameter_hash_after=after,tokenizer_vocabulary_exact=True)
