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

        return ln(e)[:,-1]@proj

    vocab=t.tensor(ids,device='cuda').long()
    order=t.as_tensor(I['ids'].astype('int64'),device='cuda')
    T,_=banks(w,3610)
    ref=np.load(out/'words1097.npz');np.testing.assert_array_equal(ref['idx'],a['idx'])
    results=[];stats=[]
    for j,h in enumerate(order):
        x=vocab[h];q=V[j,3]
        seq=t.tensor([49406,320,3610,539,320,0,10127,789,320,0,269,49407],device='cuda').repeat(len(x),1)
        seq[:,5]=x;seq[:,9]=x[0].item();Z=run(seq);S=T[h];B=(S+S[:1])*.5
        def unit(a):return F.normalize(a,dim=-1)
        vals=t.stack([u@q for u in (unit(Z),Z,unit(B),B,S)])
        assert t.isfinite(vals).all()
        rank=vals.argsort(dim=1,descending=True,stable=True).cpu().numpy(); assert np.array_equal(rank[0],ref['r'][j,0])
        results.append(rank[1:3]);stats.append(t.stack([(vals[:,1:]==vals[:,:1]).float().sum(1),vals[:,0],vals[:,1:].mean(1),t.stack([Z[0].norm(),Z[1:].norm(dim=1).mean(),B[1:].norm(dim=1).mean(),(unit(Z)[0]*S[0]).sum(),(unit(Z)*unit(B)).sum(1).mean()])]).cpu().numpy())
    tmp=out/'tmp1099.npz';np.savez_compressed(tmp,r=np.array(results,'<u2'),idx=a['idx'],stats=np.array(stats));tmp.replace(out/'words1099.npz')
