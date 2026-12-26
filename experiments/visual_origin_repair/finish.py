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
    # Join the historic result only after the evaluator has closed.
    old=D.parents[0].parent/'side-fp49-b1-z/paired.tgz'
    assert sha(old.read_bytes())=='f5f4d9354671066c1337485a665c7e7aa5881f0dddc10b1d5f0fcc0fc0c1320b'
    historic=np.empty(len(a))
    with tarfile.open(old) as archive:
        for j in (0,1):
            with np.load(io.BytesIO(archive.extractfile(f'{j}/paired.npz').read())) as part:
                for key in ('sketches','class_ids'):np.testing.assert_array_equal(part[key],z[key][j::2])
                historic[j::2]=part['AP'][:,list(part['modes']).index('Z_route')].astype(float)*100
    assert abs(historic.mean()-76.721264)<1e-5
    dot=stat(a[:,9]-historic);report.write('geometry.json',dict(OriginRoute_minus_DotRoute=dot))
    def passed(i,j,full=False):
        f=p[m[i]+'-'+m[j]];b=f['ap'];tr=f['transitions']
        ok=b['ci95'][0]>0 and b['up']>=17
        if full:ok=ok and tr['fixed']>tr['broken'] and tr['entered200']>tr['left200'] and h[:,3,i,1].mean()>h[:,3,j,1].mean()
        return bool(ok)
    checks=dict(H1=dict(primary=passed(9,8,True),symmetric=passed(10,5,True)),
                H2=dict(photo=passed(10,11),both=passed(10,12)),
                H3=dict(scale=passed(9,13),full=passed(9,14)),
                gate=dict(best=p['OriginRoute-Best202']['ap']['mean']>=2,dot=bool(dot['mean']>=2 and dot['ci95'][0]>0)))
    deltas={}
    for prev,mapping in [('P203',{**{i:i for i in range(7)},7:19,8:18})]:
        delta={}
        assert all(m[j]==read(D.parent/(prev+'/segments/0/00100.json'))['modes'][k] for j,k in mapping.items())
        for i in (0,1):
            for ptr in sorted((D.parent/(prev+'/segments')/str(i)).glob('*.json')):
                q=read(ptr);file=ptr.with_suffix('.npz');assert sha(file.read_bytes())==q['sha']
                sl=slice(2*q['start']+i,2*q['stop']+i,2)
                with np.load(file) as t:
                    np.testing.assert_array_equal(z['sketches'][sl],t['sketches'])
                    for j,k in mapping.items():
                        for key in meta['fields'][:4]:
                            name=m[j]+'-'+key
                            d=np.abs(z[key][sl,j].astype(float)-t[key][:,k]).max()
                            delta[name]=max(delta.get(name,0.),d)
        assert len(delta)==4*len(mapping) and max(delta.values())==0,delta
        deltas['maximum_absolute_error_'+prev]=delta
    report.write('decision.json',dict(checks=checks,passed={k:all(v.values()) for k,v in checks.items()},
        **deltas,scope='Ext-1 diagnostic, no transfer'))
    print(checks,flush=True);return True
if __name__=='__main__':
    for _ in range(170):
        if final():break
        time.sleep(45)
