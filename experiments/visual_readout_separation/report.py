"""P108. Reassemble scored single queries only. Never access the retrieval worker."""
import csv
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path
import numpy as np
from path_pairs import MODES,CONTEXT,TEST,GROUPS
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
    assert meta['modes']==list(MODES)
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
        np.testing.assert_array_equal(z['joint'].sum((1,2,3)),old['joint'].sum((1,2,3)))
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
    np.testing.assert_allclose(z['loss'].sum((1,2))*100+ap[:,6],100,atol=.0001,rtol=0)
    joint=z['joint'].sum(1)
    strict_fix=joint[:,0,2]
    strict_harm=joint[:,2,0]
    ambiguous=joint[:,1].sum(1)+joint[:,:,[1]].sum((1,2))-joint[:,1,1]
    for j,a in enumerate((strict_fix,strict_harm)):
        residual=z['pair_changes'][:,meta['pairs'].index([6,1]),j]-a
        assert np.all((residual>=0)&(residual<=ambiguous))
    write('strict.json',dict(contrast='B_K minus FP',signs=['negative','tie','positive'],
                              joint_FP_by_B_K=joint.sum(0),strict_fixed=strict_fix.sum(),
                              strict_broken=strict_harm.sum(),loss_B_K_grouped_by_B_K_rank_and_FP_sign=z['loss'].mean(0)*100))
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

def neighbor_effects(z, bs):
    """Summarize direct interventions conditional on pre-treatment disagreements."""
    a=bs.total(z['path_data'])
    sizes=z['joint'].sum((1,2,3))
    positives=np.rint((17100-np.sqrt(17100**2-4*sizes))/2).astype(int)
    assert (positives*(17100-positives)==sizes).all()
    cells=[]
    results={}
    for j,(base,ref) in enumerate(CONTEXT):
        t=a[:,j]
        assert (t[...,0,None]>=t[...,6:11]+t[...,11:16]).all()
        block=results[base+'-with-'+ref]=dict(possible=2*positives.sum(),used=t[...,0].sum())
        for g,label in enumerate(GROUPS):
            for r,rank in enumerate(['1-200','201-1000','1001-end']):
                v=t[:,g,r].sum((0,1))
                for m,name in enumerate(TEST):
                    cells.append(dict(base=base,ref=ref,group=label,rank=rank,mode=name,
                                      n=int(v[0]),delta=v[1+m]/v[0] if v[0] else None,
                                      flips=int(v[6+m]),ties=int(v[11+m])))
        for action,g,h in [('fix',0,1),('break',3,2)]:
            x,y=t[:,g],t[:,h]
            w=np.minimum(x[...,0],y[...,0])
            denom=w.sum((1,2))
            def value(v):
                return bs.ci((w*v).sum((1,2)),denom)
            xx=x/np.maximum(1,x[...,:1])
            yy=y/np.maximum(1,y[...,:1])
            o=block[action]=dict(target=x[...,0].sum(),other=y[...,0].sum(),overlap=denom.sum(),
                                 cells=(w>0).sum(),classes=(denom>0).sum())
            for offset,scale,key in [(1,1.,'margin'),(6,100.,'strict_flip_pp')]:
                rows_out=o[key]={}
                for k,name in enumerate(TEST):
                    u=scale*xx[...,k+offset]
                    v=scale*yy[...,k+offset]
                    rows_out[name]=dict(target=value(u),other=value(v),interaction=value(u-v))
                    if k:
                        du=scale*xx[...,offset]-u
                        dv=scale*yy[...,offset]-v
                        rows_out['B_K-'+name]=dict(target=value(du),other=value(dv),interaction=value(du-dv))
    rows('neighbors.csv',cells)
    write('matched.json',results)

def interaction(z,bs):
    x=100*z['ap_all'].astype(float)
    # Rows 2 to 4 retain natural output with fixed query or vice versa.
    edges={'mask self, redistribute':(2,0),'natural to fixed (CLS)':(3,2),
           'natural to fixed (patches)':(1,4),'CLS to message (fixed)':(1,3),
           'CLS to message (natural)':(4,2),'known control':(1,0),
           'common term removed from key':(6,1),'sketch only':(7,1),
           'photo only':(8,1),'common term removed from value':(9,1)}
    effects={k:bs.ci(bs.total(x[:,i]-x[:,j])) for k,(i,j) in edges.items()}
    for label,v in {
        'readout_by_query':x[:,1]-x[:,4]-x[:,3]+x[:,2],
        'sketch_by_photo':x[:,6]-x[:,7]-x[:,8]+x[:,1],
        'key_by_value':x[:,10]-x[:,6]-x[:,9]+x[:,1],
    }.items():
        effects[label]=bs.ci(bs.total(v))
    write('interactions.json',effects)
    # Fixed quantitative exemplars. No visual selection of cases.
    exemplars=[]
    for i,j in [(1,0),(6,1)]:
        d=x[:,i]-x[:,j]
        for mask,side in [(d>0,'help'),(d<0,'harm')]:
            ids=np.flatnonzero(mask)
            if not len(ids):continue
            k=ids[np.argmin(abs(d[ids]-np.median(d[ids])))]
            exemplars.append(dict(base=MODES[j],mode=MODES[i],case=side,sketch=IDS[k],
                             before=x[k,j],after=x[k,i],hits_before=z['hits200'][k,j],
                             hits_after=z['hits200'][k,i],first_before=z['tail'][k,j,6],
                             first_after=z['tail'][k,i,6]))
    rows('examples.csv',exemplars)

def verdict(comparisons,z):
    q=comparisons['B_K-FP']
    trans=q['transitions']
    diff=q['ap']
    # No threshold is inferred from the measured first run.
    controls=['FP','AR','FAR','NP','PRE','PERM','B_V','OLD','NO_K','NO_V','RMS','B_KV']
    delta={k:comparisons['B_K-'+k]['ap']['mean'] for k in controls}
    gate=dict(fp_gain=diff['mean']>=2,lower_positive=diff['ci95'][0]>0,loo=diff['loo'][0]>0,
              full_balance=trans['fixed']>trans['broken'],top_balance=trans['entered200']>trans['left200'],
              perm=bool(comparisons['B_K-PERM']['ap']['ci95'][0]>0),
              key_vs_value=bool(comparisons['B_K-B_V']['ap']['ci95'][0]>0),
              equal_rms=comparisons['RMS-FP']['ap']['mean']>0,
              other_readouts=all(delta[k]>=2 for k in ['AR','FAR','NP','PRE']),
              source=all(delta[k]>0 for k in ['OLD','NO_K']))
    write('gates.json',dict(screen=gate,passes_numeric_screen=all(gate.values()),controls=delta,
                              historical_FP_deviation=z['ap_all'][:,1].mean(dtype=float)*100-69.159,
                              label='development only, inspect independence and controls separately'))
    print(gate)

def report():
    meta,z=load()
    bs=Bootstrap(z['class_ids'])
    comparisons=paired(meta,z,bs)
    interaction(z,bs)
    neighbor_effects(z,bs)
    verdict(comparisons,z)

if __name__=='__main__':
    report()
