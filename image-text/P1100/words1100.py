from pathlib import Path
import sys,numpy as np,json,hashlib,torch as t
out=Path('split'+sys.argv[1]);sys.path.insert(0,'image')
sys.path.insert(0,'image/audit')
exec(Path('image/run.py').read_text().split('from launch import')[0])
from experiments.one_sketch.paths import banks
with t.inference_mode():
    t.backends.cuda.matmul.allow_tf32=False
    a=np.load(out/'frozen.npz');y=a['y'];V=t.tensor(a['V'],device='cuda');n=len(y)
    assert len(set(a['src']))==n and np.all(np.bincount(y)==40)
    c=n//40
    ck,=__import__('pathlib').Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
    w=t.jit.load(str(ck),map_location='cpu').state_dict()
    assert hashlib.sha256((out/'frozen.npz').read_bytes()).hexdigest()==json.loads((out/f'{n:05}.json').read_bytes())['input_sha']
    I=np.load(out/'words1078.npz');assert np.array_equal(I['idx'],a['idx'])
    from experiments.one_sketch.paths import IDBITS,IDSHA
    import torch.nn.functional as F


    from experiments.one_sketch.visual import Transformer,LayerNorm

    import numpy as np,base64,hashlib

    ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4')

    assert len(ids)==32875 and hashlib.sha256(ids.tobytes()).hexdigest()==IDSHA

    mask=t.full((77,77),float('-inf')).triu_(1)

    enc=Transformer(512,12,8,mask)

    enc.load_state_dict({k[12:]:x for k,x in w.items() if k.startswith('transformer.')})

    ln=LayerNorm(512);ln.load_state_dict({k[9:]:x for k,x in w.items() if k.startswith('ln_final.')})

    enc=enc.cuda().eval().requires_grad_(False);ln=ln.cuda().eval().requires_grad_(False)

    tok,pos,proj=[w[k].float().cuda() for k in ('token_embedding.weight','positional_embedding','text_projection')]

    def run(x):

        n=x.shape[1]

        for b in enc.resblocks:b.attn_mask=mask[:n,:n].to(x.device)

        e=enc((tok[x]+pos[:n]).transpose(0,1)).transpose(0,1)

        return F.normalize(ln(e)[:,-1]@proj,dim=-1)

    vocab=t.tensor(ids,device='cuda').long()
    order=t.as_tensor(I['ids'].astype('int64'),device='cuda')
    T,_=banks(w,3610);results=[]
    for j,h in enumerate(order):
        H=t.cat((h[:64],h[-32:])).reshape(48,2)
        X=vocab[H];U=T[H];q=V[j,3]
        center=F.normalize(U.sum(1),dim=-1)
        seq=t.tensor([49406,320,3610,539,320,0,0,0,320,0,269,49407],device='cuda').repeat(2,48,4,1)
        seq[:,:,:,5]=X[:,[0,1,0,1]];seq[:,:,:,9]=X[:,[0,0,1,1]]
        seq[:,:,:,6:8]=t.tensor([[10127,789],[1131,531]],device='cuda')[:,None,None]
        Z=run(seq.reshape(-1,12)).reshape(2,48,4,-1)
        v=t.stack([Z@q,(Z*center[None,:,None]).sum(-1)])
        assert t.isfinite(v).all();results.append(v.cpu().numpy())
    tmp=out/'tmp1100.npz';np.savez_compressed(tmp,v=np.array(results,'<f4'),idx=a['idx'],ids=I['ids'][:,np.r_[0:64,480:512]]);tmp.replace(out/'words1100.npz')
