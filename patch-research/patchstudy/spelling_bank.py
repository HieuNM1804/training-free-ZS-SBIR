"""Encode both segmentations with identical prompt bytes and EOT pooling."""
from template_retention_bank import words,Transformer,LayerNorm,normalize,C
from direct_core import t,np,init,save,verified
from pathlib import Path
import hashlib,json,os,time

IDS='3e577017e02d85560fff73f01af2531971122aec53e87a4e9cc640e1cf390a69'


@t.inference_mode()
def run():
    start=time.monotonic()
    file=Path(__file__).with_name('spelling_source.json')
    assert hashlib.sha256(file.read_bytes()).hexdigest()==IDS
    spec=json.loads(file.read_bytes())
    rows=spec['rows']
    assert np.array_equal(words(),[x[0] for x in rows])
    assert all(len(x)==(2 if x[0]<512 else 3) for x in rows)
    path=Path(os.environ['FP_CLIP'])
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==C['checkpoint']
    w=t.jit.load(str(path),map_location='cpu').state_dict()
    att=t.full((9,9),-t.inf).triu_(1)
    enc=Transformer(512,12,8,att)
    enc.load_state_dict({k[12:]:x for k,x in w.items() if k.startswith('transformer.')})
    ln=LayerNorm(512)
    ln.load_state_dict({k[9:]:x for k,x in w.items() if k.startswith('ln_final.')})
    enc=enc.cuda().eval().requires_grad_(False)
    ln=ln.cuda().eval().requires_grad_(False)
    token,pos,proj=[w[k].float().cuda() for k in ('token_embedding.weight','positional_embedding','text_projection')]
    def table(names):
        seq=[[49406,320,3610,539,320,*x,269,49407] for x in names]
        lengths=np.array([len(x) for x in seq])
        out=t.empty(len(seq),512,device='cuda')
        for n in [8,9]:
            ix=np.flatnonzero(lengths==n)
            if not len(ix):continue
            for b in enc.resblocks:b.attn_mask=att[:n,:n].cuda()
            for a in range(0,len(ix),128):
                idx=ix[a:a+128]
                chunk=t.tensor([seq[k] for k in idx],device='cuda')
                feats=enc((token[chunk]+pos[:n]).transpose(0,1)).transpose(0,1)
                out[idx]=normalize(ln(feats)[:,n-1]@proj)
        return out
    sha=verified(('t_ce.npy','ce_language'))
    ref=t.tensor(np.load('t_ce.npy'),device='cuda')
    err=float((table([x[:1] for x in rows])-ref).abs().max())
    assert err<1e-4,err
    split=table([x[1:] for x in rows])
    ids=np.array([x[2] for x in rows if len(x)==3])
    rnd=iter(np.random.default_rng(42).permutation(ids))
    fake=[[x[1],int(next(rnd))] if len(x)==3 else x[1:] for x in rows]
    wrong=table(fake)
    assert t.allclose(split[:26],ref[:26],atol=1e-4,rtol=1e-4)
    q=t.tensor([.05,.5,.95],device='cuda')
    def quant(x):return t.quantile((x*ref).sum(1),q).tolist()
    name=Path('spelling_text.npz')
    assert not name.exists()
    np.savez(name,split=split.cpu().numpy(),wrong=wrong.cpu().numpy())
    with name.open('rb') as f:sha2=hashlib.file_digest(f,'sha256').hexdigest()
    print('spelling',sha2)
    save('spelling_bank','text',dict(sha=sha2,text=sha,source=IDS,original=err,bpe=spec['bpe'],
         cosine=quant(split),control=quant(wrong),n=len(rows),changed=len(ids),
         collision=sum(a[1:]==b for a,b in zip(rows,fake)),device=t.cuda.get_device_name(),seconds=time.monotonic()-start))


if __name__=='__main__':
    init()
    run()
    print('DONE')
