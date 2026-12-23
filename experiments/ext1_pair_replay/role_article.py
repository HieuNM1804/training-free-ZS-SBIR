"""Text-only factorial. Never read any query, photo or benchmark label."""
from pathlib import Path
import json
from baselines.text601_k8_sum import native_clip
from . import role_prior as rp
from .radial import io,torch,np,normalize

@torch.inference_mode()
def run():
    io.setup();ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==io.visual.CHECKPOINT_SHA
    raw=native_clip.build_model(torch.jit.load(str(ck),map_location='cpu').state_dict()).float().eval().requires_grad_(False).cuda()
    tok=io.ROOT/'experiments/fixed_prefix_routing/tokens.json';ids=Path(__file__).with_name('native_ids.npy')
    assert io.sha(tok)=='9be56b19c167517729e9445c31ff8a3379ef49d1af52447b86647fb4b82cc8b4'
    assert io.sha(ids)=='d2dd8ee0a356e15508aefda8614d0f7ea5b34a4cab2d8b91d4727fcfb7dedb66'
    words=json.loads(tok.read_bytes())['ids'][0]
    same=rp.same_ids();N=len(same);di=torch.arange(N,device='cuda')
    independent=torch.ones(len(words),dtype=torch.bool,device='cuda');independent[same[same>=0]]=False
    assert independent.sum()==246
    tokens=torch.zeros(N+len(words),77,dtype=torch.long)
    for j,row in enumerate(words):tokens[N+j,:len(row)]=torch.tensor(row)
    tokens[:N,:5]=torch.tensor(words[0][:5]);tokens[:N,5]=torch.from_numpy(np.load(ids))
    tokens[:N,6:8]=torch.tensor([269,49407])
    m=int((tokens!=0).sum(1).max());m=max(m,int(tokens.argmax(1).max())+1)
    masks=[block.attn_mask for block in raw.transformer.resblocks]
    def cut(t):
        x=raw.token_embedding(t[:,:m])+raw.positional_embedding[:m]
        x=raw.transformer(x.transpose(0,1)).transpose(0,1)
        return raw.ln_final(x)[torch.arange(len(x)),t.argmax(1)]@raw.text_projection
    alltext=[];error=0.
    for med,article in [(3610,320),(1125,518),(3610,518),(1125,320)]:
        tokens[:,2]=med;tokens[:,4]=article;seq=tokens.cuda()
        for block,mask in zip(raw.transformer.resblocks,masks):block.attn_mask=mask
        idx=torch.cat([di[:64],di[-32:],torch.arange(N,N+len(words),device='cuda')])
        ref=normalize(raw.encode_text(seq[idx]))
        for block,mask in zip(raw.transformer.resblocks,masks):block.attn_mask=mask[:m,:m]
        v=normalize(torch.cat([cut(t) for t in seq.split(512)]))
        error=max(error,float((v[idx]-ref).abs().max()))
        torch.testing.assert_close(v[:N][same>=0],v[N:][same[same>=0]],atol=1e-5,rtol=0)
        alltext.append(v)
        print(med,article,error,flush=True)
    assert error<1.e-5
    out=[]
    for i,j in [(0,1),(2,3),(0,3),(2,1),(0,2),(3,1)]:
        h=(alltext[i].double()-alltext[j].double())/np.sqrt(2.)
        x,u=h[:N],h[N:]
        base=rp.log_density(x,x,di)
        out.append(torch.stack([rp.log_density(x,u,same)-base,rp.log_density(x,u[independent],torch.full_like(same,-1))-base],1).float().cpu())
        print(i,j,flush=True)
    np.savez_compressed(io.OUT/'role_article.npz',v=torch.stack(out).numpy(),same=same.cpu().numpy(),err=error,code=io.sha(__file__),rp=io.sha(rp.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
