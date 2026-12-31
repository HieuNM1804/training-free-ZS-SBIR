"""Sketch-only patch fusion. FP photos stay fixed. Oracle scores are diagnostic only."""
from study import *
PROFILE_REFS=[{'split': '1', 'N': '14179', 'ties': '0', 'beatsFP': '13197', 'gain10': '5394', 'FP': '69.15898283831584', 'best_patch': '83.16027493604325', 'FP_or_best': '83.27020732202469', 'sha256': '301b4f543cf8f0a374c8af3cc2856dd94d1a2b5a35e970790ffd46876226cda5'}, {'split': '2', 'N': '12694', 'ties': '3332', 'beatsFP': '10896', 'gain10': '6841', 'FP': '64.69150549321263', 'best_patch': '85.97171414011629', 'FP_or_best': '86.0002649790784', 'sha256': '07e55fb8cd77b2ae321210f1123e72f0bdaffe59a257ca08769c2e5379f1a961'}]

class Patches(Readouts):
    def one(self,rgb):
        if rgb.shape != (224,224,3) or rgb.dtype!=t.uint8:
            raise ValueError('one RGB sketch')
        att,v=self.read(self.stem(rgb[None]))
        f=self.message(self.pool(att,v))
        return t.cat([f,self.message(v[0])]),att[0].mean(0)

def scores(vec,att,G):
    # Mean cosine = rank by the mean of unit descriptors. Do not normalize
    # the patch average again before combining its score 1:1 with FP.
    f=vec[:,:1]; p=vec[:,1:]; b=t.arange(len(p),device=p.device)[:,None]
    order=lambda x:x.argsort(dim=1,descending=True,stable=True)
    ai=order(att)[:,:5]; ci=order((p*f).sum(-1))[:,:12]
    a=p[b,ai]; c=p[b,ci]; w=att[b,ai]; w=w/w.sum(1,True)
    candidates={'FP':f[:,0],'att1':a[:,0], 'att3':a[:,:3].mean(1), 'att5':a.mean(1),
                'all49':p.mean(1),'near3':c[:,:3].mean(1),'near5':c[:,:5].mean(1),
                'near12':c.mean(1),'att5_weighted':(a*w[:,:,None]).sum(1)}
    results=dict(zip(candidates,(t.stack(list(candidates.values()),1)@G).unbind(1)))
    sm=a@G
    results['att5_max']=sm.amax(1)
    for name in ['att3','att5','all49','near3','near5','near12','att5_weighted','att5_max']:
        results['FP+'+name]=(results['FP']+results[name])*.5
    return results,ai,(results['att5']-sm.mean(1)).abs().max()

def oracles(vec,G,aps,ai):
    p=vec[:,1:]; b=t.arange(len(p),device=p.device)[:,None]
    order=lambda x:x.argsort(dim=1,descending=True,stable=True)
    ix=order(aps)[:,:5]; ia=ai.gather(1,order(aps[b,ai])[:,:3])
    z=p[b,ix]
    return {'oracle_best':z[:,0]@G,'oracle_top3':z[:,:3].mean(1)@G,
            'oracle_top5':z.mean(1)@G,'oracle_att5_top3':p[b,ia].mean(1)@G}
@t.inference_mode()
def main():
    model=Patches(load());log('start',t.cuda.get_device_name())
    for r in PROFILE_REFS:
        j=r['split']; _,g,gl,q,y=paths('sketchy_'+j)
        def checked(p,sha):
            assert hashlib.sha256(p.read_bytes()).hexdigest() in sha,p
            return np.load(p,allow_pickle=False)
        ref=checked(Path('profile49_'+j+'.npz'),r['sha256'])
        G=t.from_numpy(checked(Path('photo'+j+'.npy'),Path('gallery_fp.log').read_text())).cuda()
        assert np.array_equal(ref['y'],y.numpy()) and G.shape==(512,len(g))
        Y=y.cuda();L=gl.cuda(); A=t.from_numpy(ref['ap']).cuda();n=0; rows=[];h=hashlib.sha256()
        cut=len(g) if j=='1' else 200;pr=100 if j=='1' else 200
        rank=t.arange(1,cut+1,device='cuda');log('split',j,len(q),len(g))
        for vec,att in query_stream(model,q,h):
            z,ai,err=scores(vec,att,G);m=n+len(vec)
            z.update(oracles(vec,G,A[n:m,1:],ai));names=list(z)
            ss=((t.stack(list(z.values()),1)+1)*.5).clamp(t.finfo(t.float32).eps,1.)
            assert err.item()<1.e-5 and t.isfinite(ss).all()
            ix=ss.argsort(dim=-1,descending=True,stable=True)[:,:,:cut]
            hit=L[ix].eq(Y[n:m,None,None]).float();cnt=hit.cumsum(2)
            ap=(hit*cnt/rank).sum(2)*100/cnt[:,:,-1].clamp_min(1)
            rows.append(t.stack([ap,cnt[:,:,pr-1]*(100/pr)],2).cpu());n=m
            if n==32 or n%2048==0:log('progress',j,n)
        v=t.cat(rows).numpy();assert n==int(r['N']) and h.hexdigest()==str(ref['rgb']) and np.isfinite(v).all()
        check=ref['ap'];errors=np.abs(v[:,[0,names.index('oracle_best')],0]-np.stack([check[:,0],check[:,1:].max(1)],1)).mean(0)
        log('errors',errors);assert max(errors)<.01
        dest=Path('ensemble49_'+j+'.npz');np.savez_compressed(dest,ap=v[:,:,0],pr=v[:,:,1],names=names,y=y.numpy(),rgb=h.hexdigest(),errors=errors)
        log('saved',j,hashlib.sha256(dest.read_bytes()).hexdigest(),dict(zip(names,v[:,:,0].mean(0,dtype=float).round(4).tolist())))
    log('DONE ensemble49')
if __name__=='__main__':main()
