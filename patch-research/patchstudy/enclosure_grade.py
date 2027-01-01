"""Pairwise concordance of blank positions and readout counterfactuals."""
from cond_grade import load_base,interval,measure
from cr_ballot import wait_for,file_hash
from selcore import init,save
from gallery import paths
from torch.nn.functional import normalize as unit
import numpy as np
import torch as t


def compare(w,white,rows,y):
    result={}
    a,b=np.triu_indices(49,k=1)
    rad=np.sum((np.indices((7,7))-3)**2,axis=0).ravel()
    mask=white[:,a]&white[:,b]&(w[:,a]!=w[:,b])
    sign=np.sign(w[:,a]-w[:,b])
    for name,m in [('any',mask),('matched',mask&(rad[a]==rad[b]))]:
        cnt=m.sum(1)
        keep=cnt>0
        data=dict(n=int(keep.sum()),pairs=int(cnt.sum()))
        for field,score in rows.items():
            good=sign*np.sign(score[:,a]-score[:,b])
            rate=50+50*(good*m).sum(1)[keep]/cnt[keep]
            data[field]=interval(rate,y[keep])
        result[name]=data
    return result


@t.inference_mode()
def run(j):
    enc=wait_for('enclosure',j)
    inp=wait_for('cond_encode',j)
    old=wait_for('cond_grade',j)
    for name,h in [(f'enclose{j}.npz',enc['sha']),(f'cond_ink{j}.npy',inp['ink']),(f'cond_rows{j}.npz',old['sha'])]:
        assert file_hash(name)==h
    V,m=load_base(j)
    new=np.load(f'enclose{j}.npz')
    prior=np.load(f'cond_rows{j}.npz')
    white=np.load(f'cond_ink{j}.npy')==0
    _,_,L,_,Y=paths('sketchy_'+j)
    y=Y.numpy()
    assert np.array_equal(y,prior['y'])
    p=prior['ap']
    w=new['w']
    assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1
    pair=compare(w,white,dict(ap=p[:,3],cls=p[:,3]-p[:,0],cos=prior['sim']),y)
    a=t.tensor(new['v'],device='cuda')
    f=V[:,0].cuda()
    z=t.cat((f[:,None],a),1)
    assert t.isfinite(z).all()
    gl=L.cuda()
    scores=[]
    for i in range(0,len(V),384):
        x=z[i:i+384]
        y0=Y[i:i+384].cuda()
        direct=x@m.G.T
        ids=(unit(x-m.mu,dim=-1)@m.H.T).topk(200,2).indices
        expanded=m.H[ids].mean(2)@m.H.T
        scores.append(measure(t.cat([direct,expanded],1),gl,y0,j).cpu())
    v=t.cat(scores).double().numpy()
    names=['original',*enc['views']]
    result=dict(device=t.cuda.get_device_name(),pairs=pair,mean_enclosed=float(w.mean()),
            sketches_with_white=int(white.any(1).sum()),blank_width_mean=float(w[white].mean()))
    for key,x in [('direct',v[:,:5]),('qe',v[:,5:])]:
        d=dict(metrics={n:u.mean(0).tolist() for n,u in zip(names,x.transpose(1,0,2))},
            diff={n:interval(x[:,1,0]-x[:,i,0],y) for i,n in enumerate(names) if i!=1})
        result[key]=d
        print(j,key,{n:round(u[0],3) for n,u in d['metrics'].items()})
    print(j,'pairs',pair)
    save('enclosure_grade',j,result)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
