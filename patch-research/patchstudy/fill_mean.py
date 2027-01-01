"""Hold out source IDs for the diagnostic. All inference is pairwise."""
from direct_core import features,post,labels,independent,init,save,t,np,verified
from ranking_depth import measure,original
from template_retention import report
from fill_location import sources
from pathlib import Path
import time,json


@t.inference_mode()
def run(j):
    for _ in range(600):
        log=Path('fill_mean_encode.log').read_text()
        if 'fill_mean_encode_'+j+'.json ' in log:break
        if 'Traceback' in log:raise RuntimeError(log[-430:])
        time.sleep(2)
    else:raise TimeoutError(j)
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    blocks=[]
    for k in ('fill_mean','fill_location'):
        x=k+j+'.npz'
        hashes[x]=verified((x,k+'_encode'))
        blocks.append(t.tensor(np.load(x)['q'],device=T.device))
    z=t.cat(blocks,dim=1)
    tags=('test','shift','reverse','white','nonwhite','full','inside','random','flat','whole')
    assert z.shape==(len(Q),len(tags),512)
    check=independent(lambda q,b:post(q.double(),T)@post(b.double(),T).T,z[:,0],B)
    assert max(check['max_abs'])<1e-10
    names,L,Y,pi=labels(j)
    rows={}
    rank=[]
    for i in range(0,len(Q),192):
        sl=slice(i,i+192)
        scores=post(z[sl].flatten(0,1).double(),T)@P.T
        scorers=dict(fp=F[sl]@H.T,p376=post(Q[sl].double(),T)@P.T)
        scorers.update(zip(tags,scores.view(-1,len(tags),len(B)).unbind(1)))
        for k,s in scorers.items():
            a,r=measure(s[:,pi],L,Y[sl],k=='test')
            rows.setdefault(k,[]).append(a)
            if r is not None:rank.append(r)
    y=Y.cpu().numpy()
    out={k:t.cat(v).numpy() for k,v in rows.items()}
    d=report(j,names,rows,L,Y,check,hashes)
    d['source']=sources(j,names,y,out)
    file='fill_location_'+j+'.json'
    hashes[file]=verified((file,'fill_location'))
    ref=json.loads(Path(file).read_bytes())
    for k,v in ref['metrics'].items():
        delta=np.array(d['metrics']['full' if k=='test' else k])-v
        assert np.abs(delta).max()<.0001
    print(j,{k:round(v[0],3) for k,v in d['metrics'].items()})
    for k,v in d['source']['hard'].items():
        old=ref['source']['hard'][k]
        assert v['classes']==old['classes'] and v['low']['n']==old['low']['n']
        print(j,k,{x:round(a,3) for x,a in v['low']['metrics'].items()})
    d['kd']=original(rows['test'],rank,L,Y)
    print('official',j,d['kd'])
    save('fill_mean',j,d)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
