"""Offline postprocessing only. Does not affect retrieval."""
from pathlib import Path
import hashlib,json,csv
import numpy as np
from family import analyze,family
H=Path(__file__).resolve().parents[2]/'.method-worktrees/paired-context-prompts/docs/results/one-sketch'
D=H/'sq_go87/diagnostic'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def load(i):
    g=D/f'g{i}';p=g/'full';meta=read(p/'summary.json');au=read(g/'probe/result.json')
    assert au==read(H/f'P87/evidence87g{i}.json')['strict']
    assert meta['full'] and meta['queries']==14179 and meta['split']=='sketchy_1'
    assert meta['paired_sha256']==sha(p/'paired.npz') and meta['audit_sha256']==sha(p/'audit.json')
    assert meta['metric_device']=='cpu' and read(g/'receipt.json')['rc']==0
    with np.load(p/'paired.npz',allow_pickle=False) as t:z=dict(t)
    assert hashlib.sha256(chr(10).join(z['sketches']).encode()).hexdigest()==meta['query_ids_sha256']
    assert len(set(z['sketches']))==14179 and len(z['sketches'])==14179
    assert z['modes'][:2].tolist()==['CLIP','Z']
    assert z['ap_all'].shape==(14179,[25,18][i])
    return z,meta,read(p/'first.json')

def merge(parts):
    a,m,first=parts[0];b,n,second=parts[1]
    for k in ('query_ids_sha256','gallery_rgb_sha256','metric_device','ties','seed'):assert m[k]==n[k],k
    for k in ('CLIP','Z'):assert first[k]==second[k],k
    for k in ('sketches','class_ids','classes','pair_fields'):np.testing.assert_array_equal(a[k],b[k])
    for k in ('ap_all','ap200','p100','hits200','ap1_100','ap101_200','ap201_1000','ap1001_end'):
        np.testing.assert_array_equal(a[k][:,:2],b[k][:,:2],err_msg=k)
    modes=['Z' if q==p==0 else f'Q{q}P{p}' for q in range(8) for p in range(5)]
    names=['Z',*a['modes'][2:],*b['modes'][2:]];assert sorted(modes)==sorted(names)
    order=[names.index(k) for k in modes]
    joint=lambda k:np.column_stack([a[k][:,1:],b[k][:,2:]])[:,order]
    ap=joint('ap_all');hits=joint('hits200');y=a['class_ids']
    return modes,ap,hits,y,joint

def process(parts,out):
    names,ap,hits,y,joint=merge(parts)
    pairs={'Z':np.zeros((len(y),10),dtype=np.int64)}
    for z,_,_ in parts:
        for i,(a,b) in enumerate(z['pairs']):
            assert b==1 and z['modes'][a] not in pairs
            c=z['pair_changes'][:,i].astype(np.int64)
            np.testing.assert_array_equal(c[:,4]-c[:,5],z['hits200'][:,a]-z['hits200'][:,b]);pairs[z['modes'][a]]=c
    tests=analyze(ap.reshape(len(y),8,5),y,8,5)
    for key,table in tests.items():
        np.savetxt(out/(key+'.csv'),table,delimiter=',',header='delta,lo,hi,simLo,simHi,looMin,looMax,nUp',comments='')
    with (out/'all40.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['name','map','p100','hits200','delta','lo','hi','simLo','simHi','looMin','looMax','nUp',*parts[0][0]['pair_fields']])
        for i,key in enumerate(names):w.writerow([key,ap[:,i].mean(dtype=float)*100,joint('p100')[:,i].mean(dtype=float)*100,hits[:,i].mean(),*tests['allpairs'][i],*pairs[key].sum(0)])
    with (out/'classes.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['class','n',*names])
        for i,name in enumerate(parts[0][0]['classes']):w.writerow([name,int((y==i).sum()),*(100*ap[y==i].mean(0,dtype=float))])
    for k in ('Z','Q7P0'):
        q=names.index('Q4P0');j=names.index(k);tail=pairs['Q4P0']-pairs[k]
        effects=np.column_stack([100*(ap[:,q].astype(float)-ap[:,j]),hits[:,q]-hits[:,j],tail[:,2]-tail[:,3]])
        print('simple -',k,'AP(pp), hits, net after 200 anchored to Z',family(effects,y)[:,:3])
if __name__=='__main__':process([load(0),load(1)],D)
