from status import *
import numpy as np,csv

def load(k,key):
    d=(R if not key else A/key)/str(k)
    m=json.loads((d/'done.json').read_text());old=json.loads((R/str(k)/'done.json').read_text())
    for tag in ['model','gallery','qsha','psha','names','nq','n']:assert m[tag]==old[tag]
    pieces=json.loads((d/('checksums.json' if key else 'segments.json')).read_text())
    xs=[];ys=[]
    for j,(name,digest,*_) in enumerate(pieces):
        f=d/(name if key else f'{j:02d}.npz');assert sha(f.read_bytes())==digest
        with np.load(f)as z:xs.append(z['x'] if key else z['x'][:,[6,17],:2]);ys.append(z['y'])
    x=np.concatenate(xs);y=np.concatenate(ys)
    assert len(y)==m['nq']==len(x) and np.isfinite(x).all()
    return x,y,m

def select(key='sensitivity237k2'):
    vals=[]
    for k in range(2):
        x,y,m=load(k,key);o,y0,_=load(k,None);assert np.array_equal(y,y0)
        assert np.array_equal(x[:,0],x[:,15]);ks=m['ks']+[32875]
        full=o[:,:,:2]
        xx=np.concatenate((x.reshape(len(x),2,15,3),np.pad(full[:,:,None,:],((0,0),(0,0),(0,0),(0,1)),constant_values=np.nan)),2)
        vals.append(xx.mean(0,dtype=float)*100)
    v=np.stack(vals,axis=2);avg=v[:,:,:,0].mean(2);choice=[ks[i]for i in avg.argmax(1)]
    with (A/'k.csv').open('w',newline='')as f:
        w=csv.writer(f);w.writerow(['metric','K','Ext1_APall','Ext1_P100','Ext1_ties','Ext2_AP200','Ext2_P200','Ext2_ties','avg'])
        for r,metric in enumerate(['dot','cos']):
            for j,size in enumerate(ks):w.writerow([metric,size,*v[r,j].ravel(),avg[r,j]])
    print(choice,flush=True);(A/'choice.json').write_text(json.dumps(choice));return choice
if __name__=='__main__':select()

