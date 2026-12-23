"""Read the frozen maps from https://proceedings.mlr.press/v139/radford21a.html. No photos used."""
from pathlib import Path
import os,json
from .role_b1inverse import t,np,nt,io,pv,normalize,source
from .native_support import native_clip

@t.inference_mode()
def run(k):
    io.setup();t.set_num_threads(2);r,c=nt.cached();a=k=='B';D,F=c['W' if a else 'N'].cuda()
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    tok=io.ROOT/'experiments/fixed_prefix_routing/tokens.json';ids=Path(__file__).with_name('native_ids.npy')
    assert io.sha(ck)==r['ck'] and io.sha(tok)==r['tok'] and io.sha(ids)==r['ids']
    model=native_clip.build_model(t.jit.load(str(ck),map_location='cpu').state_dict()).float().eval().requires_grad_(False).cuda()
    words=json.loads(tok.read_bytes())['ids'][0];z=t.zeros(len(D),77,dtype=t.long)
    if a:
        for j,row in enumerate(words):z[j,:len(row)]=t.tensor(row)
    else:
        z[:,:5]=t.tensor(words[0][:5]);z[:,5]=t.from_numpy(np.load(ids));z[:,6:8]=t.tensor([269,49407])
    R=t.cat([model.encode_text(b) for b in z.cuda().split(128)])
    err=(normalize(R)-D).abs().max().item();assert err<1e-5
    W=D.double()
    if a:
        m=pv.rebuild(*c['W']);W=(m.atoms*m.input_scale)@m.input_basis.T
        for U in (m.common,m.domain):W=W-(W@U)@U.T
        x=c['q'][:16].cuda().double();s=source(m,x);v=x@W.T
        assert (normalize(s)-normalize(v)).abs().max()<1e-9
    w=W-W.mean(0);v=model.visual;P=v.ln_post.weight.double()[:,None]*v.proj.double();L=P-P.mean(0)
    H=t.stack([(w@L.T).norm(dim=1),w.norm(dim=1),R.norm(dim=1),(D*F).sum(1)],1).cpu().numpy()
    name='role_'+k.lower()+'visvar';print(name,H.mean(0),H.std(0),err,flush=True)
    np.savez_compressed(io.OUT/(name+'.npz'),H=H,err=err,dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),caller=io.sha(Path(__file__).with_name(name+'.py')),ck=io.sha(ck))
if __name__=='__main__':run('B')
