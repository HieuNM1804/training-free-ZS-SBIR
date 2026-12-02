"""Change depiction wording only, retaining fixed corpus row identities."""
from pathlib import Path
import hashlib,json,re,sys,time,torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'caption-genre-v1'
sys.path.insert(0,str(B))
from native_clip import build_model
from caption_encoder import CaptionEncoder,digest

@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    original=P/'caption-context-v1';corpus=P/'caption-context-corpus'
    meta=json.loads((corpus/'corpus.json').read_text())
    assert hashlib.sha256((corpus/'captions.json').read_bytes()).hexdigest()==meta['captions_sha256']
    captions=json.loads((corpus/'captions.json').read_text())
    config=json.loads((Path(__file__).parent/'experiment.json').read_text())
    pattern=re.compile(r'\b(?:'+ '|'.join(config['fixed_terms'])+r')\b',re.I)
    edited=[' '.join(pattern.sub('',caption).split()) for caption in captions]
    changed=[i for i,c in enumerate(captions) if pattern.search(c)]
    assert len(changed)==4646 and all(edited[i] for i in changed)
    bank=torch.load(original/'caption-bank.pt',weights_only=True)
    construction=json.loads((original/'construction.json').read_text())
    assert hashlib.sha256((original/'caption-bank.pt').read_bytes()).hexdigest()==construction['caption_bank_sha256']
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=construction['parameter_sha256'];assert digest(model)==expected
    encoder=CaptionEncoder(model);features=bank['features'].clone()
    features[changed]=encoder.encode([edited[i] for i in changed],256)
    assert digest(model)==expected
    mask=torch.ones(len(features),dtype=torch.bool);mask[changed]=False
    assert torch.equal(features[mask],bank['features'][mask])
    torch.save(dict(features=features,support=bank['support'],corpus_sha256=meta['captions_sha256']),O/'caption-bank.pt')
    report=dict(caption_count=100000,changed_captions=len(changed),unchanged_rows_exact=True,support_unchanged=True,parameter_sha256=expected,corpus=meta,original_construction=construction,truncated=encoder.truncated,caption_bank_sha256=hashlib.sha256((O/'caption-bank.pt').read_bytes()).hexdigest(),seconds=time.time()-start)
    (O/'construction.json').write_text(json.dumps(report,indent=2))
    print('BUILD_COMPLETE',json.dumps(report),flush=True)

if __name__=='__main__':main()
