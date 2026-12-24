"""P107. Reassemble scored single queries only. Never access the retrieval worker."""
import csv
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path
import numpy as np
from pull import D, IDS, START, GALLERY, sha, read, validate

def write(name, data):
    blob = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                       default=lambda v:v.tolist())+'\n').encode()
    p = D/name
    if p.exists():
        assert p.read_bytes() == blob, p
    else:
        p.write_bytes(blob)

def rows(name, recs):
    out=io.StringIO()
    writer=csv.DictWriter(out, fieldnames=list(recs[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(recs)
    p=D/name
    if p.exists():
        assert p.read_bytes()==out.getvalue().encode()
    else:
        p.write_bytes(out.getvalue().encode())

def load():
    ref=D.parents[1]/'P91/results/g0/full'
    assert sha((ref/'paired.npz').read_bytes())==read(D.parent/'baseline.json')['files'][0]
    first=read(ref/'first.json')['CLIP']
    assert len(set(IDS))==14179
    with tarfile.open(D/'visual.tgz') as t:
        files={k:t.extractfile(k).read() for k in t.getnames()}
    assert files['plan.md']==(D/'plan.md').read_bytes()
    for k,h in START['lock'].items():
        assert sha(files['image/'+k].replace(b'\r\n',b'\n'))==h
    r0=read(D/'segments/0/00100.json')
    meta={k:r0[k] for k in ['classes','modes','fields','pairs','pair_fields']}
    assert meta['modes']==['CLIP']+[s+'_'+m for s in 'QPB' for m in ['path','pre','direct','b11','shuffle']]
    z={}
    seen=np.zeros(len(IDS),bool)
    proof=[]
    for dev in [0,1]:
        root=D/'proof'/str(dev)/'final'
        receipt=read(root/'receipt.json')
        assert sha((root/'evidence.zip').read_bytes())==receipt['zip_sha']
        with zipfile.ZipFile(root/'evidence.zip') as archive:
            assert archive.testzip() is None
            assert all((root/k).read_bytes()==archive.read(k) for k in archive.namelist())
        f=root/'image/full'
        run=read(f/'run.json')
        summary=read(f/'summary.json')
        assert summary['paired_sha256']==receipt['paired_sha']
        assert all(summary[k]==v for k,v in run.items())
        assert run['split']=='sketchy_1' and run['shard']==dev and run['seed']==42
        assert summary['gallery_rgb_sha256']==GALLERY and summary['worker']['photos']==17100
        assert summary['worker']['checkpoint']==read(D.parent/'baseline.json')['checkpoint']
        for k,h in run['code_sha256'].items():
            assert sha(files['image/'+k])==h, k
        audit=read(f/'audit.json')
        assert audit['rejected_two'] and set(audit['modes'])==set(meta['modes'])
        assert all(a['passed'] and a['max_abs']==0 for a in audit['modes'].values())
        if dev==0:
            assert read(f/'first.json')['CLIP']==first
        p=root/'image/probe'
        assert all(read(p/f'{j}-exit.json')=={'status':0,'rejected':True} for j in range(6))
        probes=sorted(p.glob('*-[0-9].json'))
        assert len(probes)==9 and read(p/'result.json')['numeric_and_fixed']
        drift=[]
        for g in probes:
            checks=read(g)['checks']
            assert set(checks)==set(meta['modes'])
            for m,c in checks.items():
                assert c['max_abs']==0 and c['passed'] and c['aligned']['exact']
                if not c['native']['exact']:
                    drift.append(dict(case=g.stem,mode=m,**c['native']))
        l=run['queries']
        assert l==len(IDS[dev::2])
        directory=D/'segments'/str(dev)
        stops=list(range(100,l,100))+[l]
        assert sorted(int(k.stem) for k in directory.glob('*.json'))==stops
        hashes=[]
        for n in stops:
            file=directory/f'{n:05d}.npz'
            r=read(file.with_suffix('.json'))
            b=file.read_bytes()
            validate(dev,n,r,b)
            assert all(r[k]==v for k,v in meta.items())
            assert r['run_sha']==sha((f/'run.json').read_bytes())
            assert r['audit_sha']==sha((f/'audit.json').read_bytes())==summary['audit_sha256']
            assert r['query_sha']==run['query_ids_sha256']
            hashes.append(r['sha'])
            idx=np.arange(r['start'],n)*2+dev
            assert not np.any(seen[idx])
            with np.load(io.BytesIO(b)) as pack:
                if z: assert set(pack.files)==set(z)
                for k in pack.files:
                    a=pack[k]
                    if k not in z:
                        z[k]=np.empty((len(IDS),*a.shape[1:]), IDS.dtype if k=='sketches' else a.dtype)
                    z[k][idx]=a
            seen[idx]=True
        for j,mode in enumerate(meta['modes']):
            for k in meta['fields']:
                mu=z[k][dev::2,j].mean(dtype=np.float64)
                assert abs(mu-summary['results'][mode]['means'][k])<1e-10
        proof.append(dict(shard=dev,queries=l,exit=0,paired_sha=receipt['paired_sha'],segments=hashes,
                          device=summary['worker']['device'],index_peak_bytes=summary['worker']['peak'],
                          total_seconds=summary['seconds'],start_utc=run['started_utc'],
                          index_and_start_s=summary['startup_and_index_s'],versions=run['versions'],
                          latency_ms=np.percentile(z['latency_s'][dev::2]*1000,[50,95,99]),drift=drift))
    assert seen.all() and np.array_equal(IDS,z['sketches'])
    with np.load(ref/'paired.npz') as old:
        for k in ['sketches','class_ids']:
            np.testing.assert_array_equal(old[k],z[k])
        assert old['classes'].tolist()==meta['classes']
        for k in ('ap_all','ap200','p100','hits200','ap1_100','ap101_200','ap201_1000','ap1001_end'):
            np.testing.assert_array_equal(z[k][:,0],old[k][:,0])
        np.testing.assert_array_equal(z['joint'].sum((1,3)),old['joint'].sum((1,3)))
    write('validation.json',dict(bundle=START['sha'],plan=START['plan'],N=len(IDS),shards=proof,
                                 baseline_exact=True,gallery=GALLERY,scope='diagnostic only'))
    return meta,z

class Bootstrap:
    def __init__(self,y):
        self.y=y
        self.weight=np.bincount(y).astype(float)
        assert len(self.weight)==25 and self.weight.min()>0
        self.draws=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)
    def total(self,values):
        v=np.zeros((25,*values.shape[1:]),np.float64)
        np.add.at(v,self.y,values)
        return v
    def ci(self,num,den=None):
        if den is None: den=self.weight
        assert den.shape==num.shape==(25,)
        boot=self.draws@den
        assert np.all(boot>0)
        vals=self.draws@num/boot
        loo=(num.sum()-num)/(den.sum()-den)
        return dict(mean=num.sum()/den.sum(),ci95=np.quantile(vals,[.025,.975]),
                    loo=[loo.min(),loo.max()],up=int((num>0).sum()),down=int((num<0).sum()))

def paired(meta,z,bs):
    modes=meta['modes']
    ap=z['ap_all'].astype(float)*100
    ap200=z['ap200'].astype(float)*100
    hits=z['hits200'].astype(int)
    bins=np.stack([z[f] for f in meta['fields'][-4:]],-1).astype(float)*100
    np.testing.assert_allclose(bins.sum(-1),ap,atol=.0001,rtol=0)
    np.testing.assert_allclose(z['loss'].sum((1,2))*100+ap[:,1],100,atol=.0001,rtol=0)
    joint=z['joint'].sum(1)
    strict_fix=joint[:,0,2]
    strict_harm=joint[:,2,0]
    ambiguous=joint[:,1].sum(1)+joint[:,:,[1]].sum((1,2))-joint[:,1,1]
    for j,a in enumerate((strict_fix,strict_harm)):
        residual=z['pair_changes'][:,0,j]-a
        assert np.all((residual>=0)&(residual<=ambiguous))
    write('strict.json',dict(contrast='Q_path minus CLIP only',signs=['negative','tie','positive'],
                              joint_CLIP_by_Q=joint.sum(0),strict_fixed=strict_fix.sum(),
                              strict_broken=strict_harm.sum(),loss_Q_grouped_by_Q_rank_and_CLIP_sign=z['loss'].mean(0)*100))
    table=[]
    classrows=[]
    comparisons={}
    for j,mode in enumerate(modes):
        info=bs.ci(bs.total(ap[:,j]))
        table.append(dict(mode=mode,mAP=info['mean'],low=info['ci95'][0],high=info['ci95'][1],
                          mAP200=ap200[:,j].mean(),P100=z['p100'][:,j].mean(dtype=float)*100,
                          hits=hits[:,j].mean(),median_AP=np.median(ap[:,j])))
        for c,name in enumerate(meta['classes']):
            ix=bs.y==c
            classrows.append(dict(mode=mode,label=name,n=ix.sum(),mAP=ap[ix,j].mean(),
                mAP200=ap200[ix,j].mean(),hits=hits[ix,j].mean(),delta=(ap[ix,j]-ap[ix,0]).mean(),
                fixed=z['pair_changes'][ix,j-1,0].sum() if j else 0,
                broken=z['pair_changes'][ix,j-1,1].sum() if j else 0,
                entered=z['entered200'][ix,j].sum(dtype=int),left=z['left200'][ix,j].sum(dtype=int)))
    for i,(a,b) in enumerate(meta['pairs']):
        changes=z['pair_changes'][:,i]
        np.testing.assert_array_equal(changes[:,4]-changes[:,5],hits[:,a]-hits[:,b])
        if b==0:
            np.testing.assert_array_equal(changes[:,4:6],np.stack([z['entered200'][:,a],z['left200'][:,a]],1))
        delta=ap[:,a]-ap[:,b]
        dda=bins[:,a]-bins[:,b]
        comparisons[modes[a]+'-'+modes[b]]=dict(
            ap=bs.ci(bs.total(delta)),ap200=bs.ci(bs.total(ap200[:,a]-ap200[:,b])),
            queries_up=(delta>0).sum(),queries_down=(delta<0).sum(),
            delta_quantiles=np.quantile(delta,[.05,.25,.5,.75,.95]),
            hits=bs.ci(bs.total(hits[:,a]-hits[:,b])),
            transitions=dict(zip(meta['pair_fields'],changes.sum(0))),
            clip_bands=[bs.ci(bs.total(d)) for d in dda.T])
    rows('metrics.csv',table)
    rows('classes.csv',classrows)
    write('paired.json',comparisons)
    return comparisons

def matched(z,bs):
    # Exact predeclared matching cells. Retain equal mass on each side, per class.
    totals=bs.total(z['path_data'])
    n=z['joint'].sum((1,2,3))
    positives=np.rint((17100-np.sqrt(17100**2-4*n))/2).astype(int)
    assert np.all(positives*(17100-positives)==n)
    effects={}
    bygroup=[]
    for j,side in enumerate('QPB'):
        a=totals[:,j]
        np.testing.assert_array_equal(a[...,7],a[...,0]*np.array([1,0,0,1])[None,:,None,None])
        for g,label in enumerate(['created','persistent','stable_correct','repaired']):
            for band,rank in enumerate(['1-200','201-1000','1001-end']):
                t=a[:,g,band].sum((0,1))
                assert t[0]>0
                for m,method in enumerate(['path','pre','direct','b11','shuffle']):
                    bygroup.append(dict(side=side,group=label,rank=rank,mode=method,
                                        n=int(t[0]),delta=t[1+m]/t[0],flip=int(t[6+m]),
                                        rate=t[6+m]/t[0],tie=int(t[11+m])))
        out=effects[side]=dict(possible=2*positives.sum(),used=a[...,0].sum())
        out['unavailable_or_ambiguous_or_pre_tie']=out['possible']-out['used']
        for title,g,h in [('fix',0,1),('harm',3,2)]:
            x=a[:,g,1:]
            y=a[:,h,1:]
            w=np.minimum(x[...,0],y[...,0])
            den=w.sum((1,2))
            def avg(v):
                return v/np.maximum(v[...,:1],1)
            X,Y=avg(x),avg(y)
            def calc(u):
                return bs.ci((w*u).sum((1,2)),den)
            result=out[title]=dict(target=x[...,0].sum(),control=y[...,0].sum(),matched_each=w.sum(),
                                    overlap_cells=(w>0).sum(),class_count=(den>0).sum())
            for key,offset,scale in [('margin',1,1),('flip_pp',6,100)]:
                t=result[key]={}
                for k,m in enumerate(['path','pre','direct','b11','shuffle']):
                    xx=X[...,offset+k]*scale
                    yy=Y[...,offset+k]*scale
                    t[m]=dict(target=calc(xx),control=calc(yy),difference=calc(xx-yy))
                    if m!='path':
                        dx=X[...,offset]*scale-xx
                        dy=Y[...,offset]*scale-yy
                        t['path-'+m]=dict(target=calc(dx),control=calc(dy),difference=calc(dx-dy))
    rows('neighbors.csv',bygroup)
    write('matched.json',effects)
    return effects

def report():
    meta,z=load()
    bs=Bootstrap(z['class_ids'])
    comparisons=paired(meta,z,bs)
    effect=matched(z,bs)
    gates={}
    for side in 'QPB':
        p=side+'_path-'
        gates[side]={}
        for k in ['CLIP',side+'_pre']:
            gates[side]['mAP_vs_'+k]=bool(comparisons[p+k]['ap']['mean']>0)
        for c in ['b11','shuffle']:
            for endpoint in ['margin','flip_pp']:
                val=effect[side]['fix'][endpoint]['path-'+c]['difference']
                gates[side][endpoint+'_vs_'+c]=bool(val['ci95'][0]>0)
        gates[side]['pass_all']=all(gates[side].values())
    write('gates.json',gates)
    print(gates)

if __name__=='__main__':
    report()
