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
    f=D.parent/'P184/group.npy';assert sha(f.read_bytes())=='91656b46c8e355f60401ec6792eb060b0ca2f51de591df45c6b21289d70aa5d0'
    low=np.load(f);assert low.sum()==2291 and (a[low,4]<50).all()
    stats={}
    for group,sub in [('hard',low),('other',~low),('all',np.ones_like(low))]:
        row={};stats[group]=row
        def ci(v,d=1.):return bs.ci(bs.total(v*sub),bs.total(d*sub))
        def metrics(i,j=None):
            def diff(x):return x[:,i] if j is None else x[:,i]-x[:,j]
            return dict(ap=ci(diff(a)),source=ci(100*diff(h[:,7,:,2])),other_ap=ci(100*diff(h[:,7,:,5])),fix=ci(100*diff(h[:,3,:,1]),h[:,3,0,0]),hits=ci(diff(z['hits200'].astype(float))),margin=ci(diff(h[:,7,:,4])))
        for i in range(len(m)):row[m[i]]=metrics(i)
        for i,j in [(6,5),(6,13),(6,11),(6,7),(6,9),(5,12),(9,8),(11,10),(6,4)]:row[m[i]+'-'+m[j]]=metrics(i,j)
    def good(names,fields,group='hard'):
        return all(stats[group]['U9-'+k][v]['ci95'][0]>0 for k in names for v in fields)
    ctrl=['A9','Uperm'];y=['other_ap','fix']
    out=dict(H1=good(ctrl,['source']),H2=good(ctrl,y),H3=good(['U11'],y),H4=good(['Uperm'],['ap','hits'],'all'))
    report.write('decision.json',dict(checks=out,estimates=stats,scope='diagnostic only'))
    print(out,flush=True);return True
if __name__=='__main__':
    for _ in range(170):
        if final():break
        time.sleep(45)
