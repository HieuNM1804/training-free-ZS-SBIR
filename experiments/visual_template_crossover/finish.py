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
    checks={}
    for s in ('DP','DD','PP','PD'):
        key=s+'_asym'; pair=p[s+'01-'+s+'10']['transitions']
        checks[s]=dict(positive=ap[key]['ci95'][0]>0,classes=ap[key]['up']>=17,
            net=pair['fixed']>pair['broken'],hits=res['hits'][key]['mean']>0,
            margin=res['margin'][key]['mean']>0,deep=res['deep'][key]['mean']>0)
    passed=dict(H1=all(all(checks[s].values()) for s in ('DD','PP','PD')),
        H2=all(ap[s+t]['ci95'][0]>0 for s in checks for t in ('_q0','_q1')),
        template=ap['PD_asym']['ci95'][1]<0 and ap['DP_asym']['ci95'][0]>0 and ap['reversal']['ci95'][0]>0)
    matched={5:5,9:7,10:15,11:19}
    for i in (0,1):
        files=sorted((D.parent/'P205/segments'/str(i)).glob('*.json'));assert len(files)==71
        for ptr in files:
            q=read(ptr);file=ptr.with_suffix('.npz');assert sha(file.read_bytes())==q['sha']
            sl=slice(2*q['start']+i,2*q['stop']+i,2)
            with np.load(file) as t:
                np.testing.assert_array_equal(z['sketches'][sl],t['sketches'])
                for key in meta['fields'][:4]:np.testing.assert_array_equal(z[key][sl][:,list(matched)],t[key][:,list(matched.values())])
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
    report.write('decision.json',dict(checks=checks,passed=passed,matched_P205=matched,
        maximum_absolute_error_P203=delta,scope='diagnostic only'))
    print(checks,delta,flush=True);return True
if __name__=='__main__':
    for _ in range(170):
        if final():break
        time.sleep(45)
