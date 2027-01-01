"""Cross the position and blank token interventions and score in one gallery order."""
from direct_core import features,labels,post,evaluate,init,save,t,np,verified,interval
from second_order import compare
from pathlib import Path
import time


@t.inference_mode()
def run(j):
    f=Path('canvas'+j+'.npy')
    for _ in range(240):
        s=Path('canvas_encode.log').read_text()
        if j+' canvas ' in s:break
        if 'Traceback' in s:raise RuntimeError(s[-550:])
        time.sleep(2)
    digest=verified((f,'canvas_encode'))
    c=Path('cut_features'+j+'.npz')
    sha=verified((c,'stroke_cuts'))
    sk=t.tensor(np.load(f),device='cuda')
    mid=t.tensor(np.load(c)['x'][:,4],device='cuda')
    F,H,Q,B,U,V,hashes=features(j)
    names,L,Y,pi=labels(j)
    T=U.double()
    P=post(B.double(),T)
    rows={}
    keys=['A','B','avgpos','C','D','south','east','se']
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        x=sk[sl].unbind(1)
        for k,g in zip(keys+['mid'],[*x,mid[sl]]):
            a=post(g.double(),T)@P.T
            rows.setdefault(k,[]).append(evaluate(a[:,pi],L,Y[sl],j).cpu())
    a={k:t.cat(v).double().numpy() for k,v in rows.items()}
    a['corners']=np.mean([a[k] for k in keys[4:]],axis=0)
    y=Y.cpu().numpy()
    d=compare(a,y,'A')
    p=(a['B']-a['A']+a['D']-a['C'])/2
    b=a['D']-a['A']-p
    cross=a['D']-a['B']-a['C']+a['A']
    d['attribution']={k:[interval(v[:,h],y) for h in [0,2,3]] for k,v in
          [('positions',p),('new_blanks',b),('interaction',cross),('center_corners',a['mid']-a['corners'])]}
    d.update(sha=digest,mid=sha,inputs=hashes,peak=t.cuda.max_memory_allocated(),device=t.cuda.get_device_name())
    assert abs(d['metrics']['A'][0]-[76.442,75.322][int(j)-1])<.005
    print(j,{k:round(v[0],3) for k,v in d['metrics'].items()})
    print({k:v[0] for k,v in d['attribution'].items()})
    save('canvas_grade',j,d)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
