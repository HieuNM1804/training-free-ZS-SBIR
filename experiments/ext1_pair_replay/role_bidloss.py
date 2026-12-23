import os,time
from .role_b1inverse import pv,io,t,np,nt,normalize

@t.inference_mode()
def run(k):
    io.setup();t.set_num_threads(2);r,c=nt.cached();D={};tag='role_'+k.lower()+'idloss'
    g=t.from_numpy(r['g']).cuda().long();s=r['s'];y=g[s];a=t.arange(1,len(g)+1,device='cuda').double()
    path=io.META/'idloss22.pt';bank={}
    for h in ('BW' if k=='B' else 'N'):
        if h=='B':Q=pv.query(pv.rebuild(*c['W']),c['q'].cuda(),601,30.);G=c['g'].cuda()
        else:Q,G=[t.cat([(100*(x.cuda()@T.T)).softmax(1) for x in c[u].split(512)]) for u,T in zip('qg',c[h].cuda())]
        rows=[];aps=[];mass=[]
        for i in range(0,len(y),64):
            v=Q[i:i+64]@G.T;o=((v.cpu()+1)*.5).topk(len(g),1).indices.cuda()
            hit=g[o]==y[i:i+64,None];P=hit.sum(1,True);w=hit/(P*a)
            pos=w*(~hit).cumsum(1);neg=(~hit)*w.flip(1).cumsum(1).flip(1)
            loss=pos.sum(1,True);aps.append(1-loss);mass.append((loss-neg.sum(1,True)).abs())
            rows.append(((pos+neg)/loss.clamp_min(1e-25)).sqrt().float().scatter(1,o,((pos+neg)/loss.clamp_min(1e-25)).sqrt().float()).cpu())
        X=t.cat(rows);D[h]=t.cat(aps).flatten().cpu().numpy();bank[h]=X
        D[h+'err']=t.cat(mass).max().item();print(h,D[h].mean(),D[h+'err'],flush=True);del Q,G
    if k=='B':
        assert not path.exists();tmp=path.with_suffix('.part');t.save(bank,tmp);tmp.rename(path)
    else:
        for _ in range(240):
            if path.exists():break
            time.sleep(1)
        bank.update(t.load(path,mmap=True,weights_only=True));compare(bank,g,s,D)
    np.savez_compressed(io.OUT/(tag+'.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ck=io.visual.CHECKPOINT_SHA,**D)

def compare(bank,g,s,D):
    y=g[s];ctx={};groups=[np.flatnonzero(s==i) for i in np.unique(s)]
    a,b=np.concatenate([v[np.array(np.triu_indices(len(v),1)).T] for v in groups],axis=0).T
    a,b=t.from_numpy(a).cuda(),t.from_numpy(b).cuda()
    for k in 'BWN':
        X=bank[k].cuda();parts=[]
        for i in range(0,len(s),256):
            h=X[i:i+256].double().square();r=t.zeros(len(h),25,device='cuda',dtype=t.double)
            r.scatter_add_(1,g.expand_as(h),h);r.scatter_(1,y[i:i+len(h),None],0.);parts.append(r.sqrt())
        ctx[k]=X,t.cat(parts)
    def affin(left,right,u,v):
        r=[]
        for i,j in zip(u.split(256),v.split(256)):
            x=ctx[left][0][i].double()*ctx[right][0][j];p=(x*(g==y[i,None])).sum(1)
            z=(ctx[left][1][i]*ctx[right][1][j]).sum(1)
            r.append(t.stack([p,x.sum(1)-p,z],1))
        return t.cat(r)
    m=t.arange(len(s),device='cuda')
    for k,j in ['BN','BW','WN']:
        D[k+j+'same']=affin(k,j,m,m).cpu().numpy()
        D[k+j+'diff']=((affin(k,j,a,b)+affin(k,j,b,a))/2).cpu().numpy()
        print(k,j,flush=True)
    D['a']=a.cpu().numpy();D['b']=b.cpu().numpy()
if __name__=='__main__':run('B')
