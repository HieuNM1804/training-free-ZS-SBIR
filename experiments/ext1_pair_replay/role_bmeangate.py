from .role_bpolar import source
"""Decompose the last visual LN before and after P and through native text heads."""
from .role_bpolar import t,np,io,nt,wb,normalize,os,metric,pv,read

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();lab=t.from_numpy(r['g']);y=lab[r['s']];D={}
    ln=v.ln_post;A,B=c['W'].cuda();src=t.as_tensor(r['s'],dtype=t.long)
    def get(key):
        f=io.META/f'trace601_{key}.pt';D['file'+key]=io.sha(f)
        return t.load(f,weights_only=True,mmap=True,map_location='cpu')[:,-1].contiguous().cuda()
    h=t.cat([get(j) for j in 'qg']);z=t.nn.functional.layer_norm(h,(768,),eps=ln.eps)
    D['err']=float((ln(h)-(z*ln.weight+ln.bias)).abs().max())
    def score(u,Q,G):
        out=[]
        for i in range(0,len(y),64):
            sl=slice(i,i+64);s=(Q[sl]@G.T).cpu();hit=y[sl,None]==lab
            a=metric.evaluate.batched_metrics(s,y[sl],lab,0,100);w=s.gather(1,src[sl,None])
            auc=(((s<w)*hit).sum(1)+.5*(((s==w)*hit).sum(1)-1))/(hit.sum(1)-1)
            out.append(t.cat((a,auc[:,None]),1))
        D[u]=t.cat(out).numpy();print(u,D[u].astype(float).mean(0),flush=True)
    def project(f):
        return tuple(t.cat([normalize(b@v.proj,dim=1) for b in arr.split(64)])
                     for arr in f.split([len(y),len(lab)]))
    post=t.cat([ln(b) for arr in h.split([len(y),len(lab)]) for b in arr.split(64)])
    for key,arr in zip('qg',project(post)):
        assert t.equal(arr,c[key].cuda()),key
    print('exact native both',D['err'],flush=True)
    Q,G=project(post);q,g=project(z*ln.weight)
    m=pv.rebuild(*c['W'])
    prob=source(m,Q).softmax(1) if k=='B' else (100*(Q@A.T)).softmax(1).double()
    vec=pv.query(m,Q,601,30.) if k=='B' else normalize(prob@m.output_atoms,dim=1).float()
    for i,b in enumerate([g,G]):
        l=b@B.T;centered=l-l.mean(1,keepdim=True)
        D['invariant'+str(i)]=float(((100*l.double()).softmax(1)-(100*(l.double()-l.double().mean(1,keepdim=True))).softmax(1)).abs().max())
        score('lin'+str(i),prob.float(),l)
        score('cen'+str(i),prob.float(),centered)
        score('prob'+str(i),prob.float(),(100*l).softmax(1))
    np.savez_compressed(io.OUT/('role_'+k.lower()+'meangate.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')
