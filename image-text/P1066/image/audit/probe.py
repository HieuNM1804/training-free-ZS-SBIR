import json, os, sys, traceback, time
from pathlib import Path
from launch import SHA, launch, manifest, stage, digest
from ranks import ATOL, compare


def run(root, lock, out):
    dest = out/'code'
    modes = stage(root, dest, lock)
    if 'CLIP' not in modes or len(modes)<2:
        raise ValueError('baseline and candidate required')
    sys.path.insert(0,str(root))
    from experiments.one_sketch import evaluate as e
    np,t = e.np,e.torch
    t.set_num_threads(1)
    names = sorted(e.data.UNSEEN_CLASSES['sketchy_'+sys.argv[1]])
    photos, paths = e.ext1_paths(names, True)
    from experiments.one_sketch.diagnostics import boundary
    a=next(p for p in paths if boundary(e.pixels(p))[1])
    queries={'A':a,'B':next(p for p in paths if p.parent!=a.parent and not boundary(e.pixels(p))[1])}
    ids105=np.linspace(0,len(photos)-1,512,dtype=np.int64)
    photos=[photos[i] for i in ids105]
    assert len({p.parent.name for p in photos})==len(names)
    ids = np.arange(len(photos))
    cases = [(ids,'A'),(ids,'ABA'),(ids,'BA'),(ids[::-1].copy(),'A'),
             (ids[::2],'A'),(np.r_[ids[::2],ids[1::2]],'A')]
    plan = out/'plan.json'
    blocked = [e.INPUT/'sketch',e.INPUT,plan,root/'tf_sbir/data.py']
    e.save(plan,dict(subset_ids=ids105.tolist(),lock=lock,modes=modes,seed=42,coverage=e.COVERAGE,fields=e.FIELDS,
        cases=[(len(i),s) for i,s in cases],blocked=list(map(str,blocked)),
        queries={k:str(p) for k,p in queries.items()},shape=[1,224,224,3],
        score_atol=ATOL,rtol=0,raw_gap=2*ATOL,kd_gap=float(ATOL+2*np.finfo('f').eps),
        fixed_rank_metric_atol=0,ties='CPU KD topk per cutoff, native and aligned',
        python=sys.version,torch=t.__version__,numpy=np.__version__,checkpoint=SHA,
        stage={str(p.relative_to(dest)):digest(p) for p in dest.rglob('*') if p.is_file()}))
    refs, rgb_refs = {}, {}
    ok, exact = True, True
    for n,(ix,seq) in enumerate(cases):
        with (out/f'{n}.stderr').open('xb') as err, launch(dest,out/f'tmp{n}',err,blocked) as (w,proof):
            e.save(out/f'{n}-guard.json',proof)
            meta,rgb = e.index(w,[photos[i] for i in ix])
            e.save(out/f'{n}.json',dict(meta=meta,rgb=rgb,pid=w.pid,ids=ix.tolist()))
            if n==0:
                original = rgb
            if (meta['modes']!=modes or meta['photos']!=len(ix) or meta['checkpoint']!=SHA
                    or not {'open','openat','socket','process_vm_readv'} <= set(meta['denied'])
                    or (n<3 and rgb!=original)):
                raise RuntimeError('worker metadata')
            for j,key in enumerate(seq):
                pixels = e.pixels(queries[key])
                if pixels.shape!=(224,224,3) or pixels.dtype!=np.uint8:
                    raise ValueError('invalid RGB')
                raw = pixels.tobytes()
                h = e.digest(raw)
                if rgb_refs.setdefault(key,h)!=h or len(set(rgb_refs.values()))!=len(rgb_refs):
                    raise RuntimeError('RGB identity')
                start = time.monotonic()
                e.send(w,raw)
                buf = w.stdout.read(4*len(modes)*len(ix))
                assert len(w.stdout.read(4*512*4))==4*512*4
                seconds = time.monotonic()-start
                x = t.from_numpy(np.frombuffer(buf,dtype='<f4').reshape(len(modes),len(ix)).copy())
                if not t.isfinite(x).all():
                    raise ValueError('scores')
                np.save(out/f'{n}-{j}.npy',x.numpy())
                gallery = t.tensor([names.index(p.parent.name) for p in photos])
                report = compare(e,x,refs.setdefault(key,x),ix,names.index(queries[key].parent.name),gallery,modes,n<3)
                e.save(out/f'{n}-{j}.json',dict(key=key,rgb=h,seconds=seconds,checks=report))
                ok &= all(m['passed'] for m in report.values())
                exact &= all(m[k]['exact'] for m in report.values() for k in ('aligned','native'))
            e.send(w,bytes(2*e.RGB_BYTES))
            rejected = w.stdout.read(7)==b'REJECT\n'
            w.stdin.close()
            status = w.wait(timeout=60)
            e.save(out/f'{n}-exit.json',dict(status=status,rejected=rejected))
            ok &= rejected and status==0
    e.save(out/'result.json',dict(numeric_and_fixed=ok,exact_rank_metrics=exact,passed=ok))
    if not ok:
        raise RuntimeError('Review numeric checks and tie drift before full')


if __name__=='__main__':
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2]=='--manifest':
        print(json.dumps(manifest(root),indent=2))
    else:
        out = Path(sys.argv[3]).resolve()
        out.mkdir(parents=True)
        try:
            run(root,json.loads(Path(sys.argv[2]).read_bytes()),out)
        except BaseException:
            (out/'failure.txt').write_text(traceback.format_exc())
            raise

