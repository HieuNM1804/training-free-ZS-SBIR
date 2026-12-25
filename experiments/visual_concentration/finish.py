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
    for ptr in sorted((D.parent/'P131/segments').rglob('*.json')):
        q=read(ptr);file=ptr.with_suffix('.npz');assert sha(file.read_bytes())==q['sha']
        i=int(ptr.parent.name);sl=slice(2*q['start']+i,2*q['stop']+i,2)
        with np.load(file) as a:
            for k in meta['fields']:
                np.testing.assert_array_equal(z[k][sl][:,[6,7,8,14,15]],a[k][:,[6,7,8,13,14]])
    A=100*z['ap_all'].astype(float);h=z['hits200'].astype(float);p=z['path_data'][:,3:].sum(1)
    M=100*(p[:,:,4]-p[:,:,5]);out={};gates={}
    for side,x,c,r,l,a,b,sgn in [('Q',7,5,10,12,14,16,-1),('P',8,9,11,13,15,17,1)]:
        def stat(u):return bs.ci(bs.total(u))
        v=out[side]={}
        for n,t in [('shared',c),('axis',l),('residual',r)]:
            comp=1 if t==r else x
            v[n]=stat(A[:,t]-A[:,comp]);u,w=v[n]['ci95']
            gates[side+n]=bool(u>=-.3 and w<=.3 and (t==r or sgn*(A[:,t]-A[:,1]).mean()>0))
        for n,t in [('ap',A),('hits',h),('matched',M)]:
            v[n]=stat(t[:,x]-(t[:,a]+t[:,b])/2);gates[side+n]=bool(min(sgn*v[n]['ci95'])>0)
            v[n+'_odd']=stat((t[:,a]-t[:,b])/2)
    report.write('decision.json',dict(effects=out,gates=gates,passed=all(gates.values())))
    print('gates',gates,'mAP',A.mean(0),flush=True)
    return True
if __name__=='__main__':
    for j in range(55):
        if final():break
        time.sleep(43)
