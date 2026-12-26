"""Verify all segments against both full Kaggle archives and P115 before final analysis."""
from pull import *
import report,breadth

def final():
    if (D/'whole-vs-segments.json').exists():return offline()
    r=status();print(r['at'],[(s['pid'],s['rc'],s['saved'][-1:]) for s in r['states']],flush=True)
    if any(s['rc'] is None for s in r['states']):return False
    assert all(s['rc']==0 and s['done'] for s in r['states'])
    source=(Path(report.__file__).parent/'check_remote.py').read_text('utf8');f=D/'whole-vs-segments.json'
    if not f.exists():
        result=get('import sys\nresult=subprocess.check_output([sys.executable,"-B","-c",'+repr(source)+'],text=True)\nprint(result)');print(result)
        for a in result:
            j=a['gpu'];evidence(j,'final');assert a['sha']==read(D/'proof'/str(j)/'final/receipt.json')['paired_sha']
        f.write_text(json.dumps(dict(at=now(),source=sha(source.encode()),devices=result),indent=2))
    return offline()

def offline():
    f=D/'whole-vs-segments.json'
    source=(Path(report.__file__).parent/'check_remote.py').read_text('utf8')
    assert sha(source.encode())==read(f)['source']
    if not all(len(list((D/'segments'/str(i)).glob('*.json')))==71 for i in (0,1)):return False
    meta,z=report.load();bs=report.Bootstrap(z['class_ids'])
    for i in (0,1):
        for ptr in sorted((D.parent/'P115/segments'/str(i)).glob('*.json')):
            q=read(ptr);file=ptr.with_suffix('.npz');assert sha(file.read_bytes())==q['sha']
            sl=slice(2*q['start']+i,2*q['stop']+i,2)
            with np.load(file) as a:
                for k in ['ap_all','ap200','p100','hits200','ap1_100','ap101_200','ap201_1000','ap1001_end']:
                    np.testing.assert_array_equal(z[k][sl][:,:5],a[k][:,[0,1,2,6,8]])
                np.testing.assert_array_equal(z['pair_changes'][sl][:,:4],a['pair_changes'][:,[0,1,5,7]]);np.testing.assert_array_equal(z['sketches'][sl],a['sketches'])
    print('P115 exact incl Qproj P01 Psham',len(z['sketches']))
    report.paired(meta,z,bs);breadth.breadth(z,bs)
    a=100*z['ap_all'].astype(float);m=meta['modes'];p=report.read(D/'paired.json')
    stat=lambda u:bs.ci(bs.total(u))
    h=z['path_data'];assert np.max(np.abs(h[:,3:5].sum(1)-h[:,0]))<1e-8
    from partition import assess
    res=assess(meta,z,bs);ap=res['ap']
    t=p['Center-Best202']['transitions']
    checks=dict(interaction=dict(base=ap['base_cross']['ci95'][0]>0,
        reduction=ap['reduction']['ci95'][0]>0,classes=ap['reduction']['up']>=17,
        rescue=ap['rescue_change']['ci95'][0]>0),
        preferred_axis=dict(dominates=ap['radius']['ci95'][1]<0,
        main=ap['direction_minus_radius']['ci95'][0]>0,
        broad=ap['direction_minus_radius']['up']>=17),
        retrieval=dict(gain=ap['center']['mean']>=2,positive=ap['center']['ci95'][0]>0,
        classes=ap['center']['up']>=17,net=t['fixed']>t['broken'],
        hits=res['hits']['center']['mean']>0,margin=res['margin']['center']['mean']>0,
        hard=res['deep']['center']['mean']>0,visual=ap['visual']['mean']>=2))
    prior={9:15,10:14,11:10}
    previous={}
    for i in (0,1):
        for ptr in sorted((D.parent/'P206/segments'/str(i)).glob('*.json')):
            q=read(ptr);file=ptr.with_suffix('.npz');assert sha(file.read_bytes())==q['sha']
            sl=slice(2*q['start']+i,2*q['stop']+i,2)
            with np.load(file) as data:
                np.testing.assert_array_equal(z['sketches'][sl],data['sketches'])
                for j,k in prior.items():
                    for key in meta['fields'][:4]:
                        name=m[j]+'-'+key
                        dist=np.abs(z[key][sl,j].astype(float)-data[key][:,k]).max()
                        previous[name]=max(previous.get(name,0.),dist)
    assert len(previous)==12 and max(previous.values())==0,previous
    mapping={**{i:i for i in range(7)},7:19,8:18}
    delta={}
    assert all(m[j]==read(D.parent/'P203/segments/0/00100.json')['modes'][k] for j,k in mapping.items())
    for i in (0,1):
        for ptr in sorted((D.parent/'P203/segments'/str(i)).glob('*.json')):
            q=read(ptr);file=ptr.with_suffix('.npz');assert sha(file.read_bytes())==q['sha']
            sl=slice(2*q['start']+i,2*q['stop']+i,2)
            with np.load(file) as t:
                np.testing.assert_array_equal(z['sketches'][sl],t['sketches'])
                for j,k in mapping.items():
                    for key in meta['fields'][:4]:
                        name=m[j]+'-'+key
                        d=np.abs(z[key][sl,j].astype(float)-t[key][:,k]).max()
                        delta[name]=max(delta.get(name,0.),d)
    assert len(delta)==36 and max(delta.values())==0,delta
    report.write('decision.json',dict(checks=checks,passed={key:all(v.values()) for key,v in checks.items()},
        maximum_absolute_error_P206=previous,maximum_absolute_error_P203=delta,scope='diagnostic only'))
    print(checks,delta,flush=True);return True
if __name__=='__main__':
    for _ in range(170):
        if final():break
        time.sleep(45)
