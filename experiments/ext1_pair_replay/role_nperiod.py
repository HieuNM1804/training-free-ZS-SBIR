"""Pre-EOT reliability test. Only query features and one fixed dictionary."""
from .role_b1inverse import source,pv,io,t,np,nt,normalize
from baselines.text601_k8_sum import native_clip
import json,os
from pathlib import Path

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(2);r,c=nt.cached();tag=Path(__file__).stem
    B=tag=='role_bperiod';q=c['q'].cuda();T=c['W' if B else 'N'][0].cuda()
    tok=t.zeros(len(T),77,dtype=t.long)
    if B:
        f=io.ROOT/'experiments/fixed_prefix_routing/tokens.json';assert io.sha(f)==r['tok']
        for i,row in enumerate(json.loads(f.read_bytes())['ids'][0]):tok[i,:len(row)]=t.tensor(row)
        L=source(pv.rebuild(*c['W']),q);weight,idx=L.softmax(1).max(1)
    else:
        f=Path(__file__).with_name('native_ids.npy');assert io.sha(f)==r['ids']
        tok[:,:5]=t.tensor([49406,320,3610,539,320]);tok[:,5]=t.from_numpy(np.load(f));tok[:,6:8]=t.tensor([269,49407])
        weight,idx=zip(*[(100*(a@T.T)).softmax(1).max(1) for a in q.split(64)])
        weight,idx=t.cat(weight),t.cat(idx)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'));assert io.sha(ck)==r['ck']
    raw=native_clip.build_model(t.jit.load(str(ck),map_location='cpu').state_dict()).float().eval().requires_grad_(False).cuda()
    out=[]
    for z in tok.cuda().split(128):
        x=raw.token_embedding(z)+raw.positional_embedding
        h=raw.transformer(x.transpose(0,1)).transpose(0,1);k=z.argmax(1);b=t.arange(len(k),device='cuda')
        assert (k>=7).all() and t.isin(z[b,k-1],z.new_tensor([269,1818])).all()
        v=raw.ln_final(h)[b[:,None],t.stack([k,k-2,k-1,k*0+4],1)]@raw.text_projection
        out.append(normalize(v,dim=-1))
    V=t.cat(out).double();errs=t.stack([(V[:,0]-T).abs().max(),(V[:,3]-V[0,3]).abs().max()]);print(errs)
    assert errs.max()<1e-5
    e=V[:,:1];w=V[:,1:];d=normalize(w-(e*w).sum(2,True)*e,dim=2)
    r0=d[:,1:2];w0=w[:,1:2];mu=w0.mean(0,keepdim=True)
    order=np.random.default_rng(42).permutation(len(e));other=np.empty_like(order);other[order]=np.roll(order,1)
    assert (other!=np.arange(len(e))).all()
    def ortho(z,k):return normalize(z-(z*k).sum(2,True)*k,dim=2)
    u=ortho(mu,e);v=ortho(w0[other],e);part=ortho(r0,u)
    a=(t.cat([r0,u,v,part],1)[idx]*q.double()[:,None]).sum(2)
    ref=io.OUT/('role_baxis.npz' if B else 'role_naxis.npz');prev=np.load(ref)
    assert np.abs(prev['data'][:,-1]-weight.cpu().numpy()).max()<1e-6
    np.savez_compressed(io.OUT/(tag+'.npz'),idx=idx.cpu().numpy(),a=a.cpu().numpy(),weight=weight.cpu().numpy(),err=errs.cpu().numpy(),code=io.sha(__file__),ref=io.sha(ref),ck=io.sha(ck),tok=io.sha(f),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
