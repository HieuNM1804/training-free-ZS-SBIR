"""Persist bridge evidence and package reproducible sources, without inference."""
from pathlib import Path
import hashlib,json,zipfile

ROOT=Path(__file__).resolve().parents[2]
def main():
    text=(ROOT/'.cache/collection-latest.txt').read_text(encoding='utf-8-sig')
    records=json.loads(next(s[len('RESULT_JSON '):] for s in text.splitlines() if s.startswith('RESULT_JSON ')))
    for name,value in records.items():
        path=ROOT/'docs/results'/name
        assert path.resolve().is_relative_to((ROOT/'docs/results').resolve())
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value,indent=2))
    splits=['sketchy_1','sketchy_2','tuberlin']
    counts=[(14179,17100),(12694,12552),(2130,27262)]
    complete={}
    for family in ['top1', 'anchor', 'denoise', 'contrast', 'pursuit', 'centered', 'orthogonal', 'posterior', 'language', 'caption', 'gloss', 'density', 'lexicon', 'joint', 'spectral', 'fusion', 'nonnegative', 'softtoken', 'target', 'depth', 'output', 'targetfusion', 'refined', 'adaptive', 'coherent', 'common', 'commonrefined', 'commongeometry', 'synset', 'commonjoint', 'entropy', 'localcontrast', 'captionwords', 'coordinates', 'affine', 'rotationquery', 'frequent']:
        names=[f'text-{family}-full-v1/{s}.json' for s in splits]
        if not all(n in records for n in names):continue
        rows=[records[n] for n in names]
        for r,(q,g) in zip(rows,counts):
            assert r['queries']==q and r['gallery']==g and r['full_benchmark']
            assert r['official_evaluator'] and r['gallery_unchanged']
            assert not r['training'] and not r['gradient'] and not r['augmentation']
        complete[family]=rows
    historical={}
    with zipfile.ZipFile(ROOT/'docs/results/strict-shape-exact-v1/evidence.zip') as z:
        for split in splits:historical[split]=json.loads(z.read(split+'.json'))['reports']['primary_all601']
    out=ROOT/'docs/results/text-query-current';out.mkdir(exist_ok=True)
    best=max(complete,key=lambda name:sum(r['mAP'] for r in complete[name])/3)
    report=dict(date='2026-12-02',completed_families=list(complete),current=list(complete)[-1],
        current_results=complete[list(complete)[-1]],
        best_observed_current_scope=dict(family=best,results=complete[best],
            comparison='Descriptive mean over three full metrics; not an inference selection rule.'),
        published_sota_reproduction=None,
        excluded_historical_reference=dict(results=historical,
            reason='Uses photo-vocabulary scoring; excluded under the current repository restriction.'),
        protocol_caveat='Repeated benchmark exposure is exploratory research, not an untouched test claim. All new hyperparameter selections use the globally class-disjoint seen cache.',
        goal_status='active')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    with zipfile.ZipFile(out/'sources.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in (ROOT/'research/public_text_query').glob('*.py'):z.write(f,'sources/'+f.name)
        for f in (ROOT/'.cache/kd-sbir-official').glob('*.py'):z.write(f,'official/'+f.name)
        z.write(ROOT/'.cache/runtime-sources/base/words.json','words.json')
        for f in (ROOT/'.cache/runtime-sources/base').rglob('*'):
            if f.is_file() and f.suffix in ['.py','.json','.txt']:
                z.write(f,'runtime/'+f.relative_to(ROOT/'.cache/runtime-sources/base').as_posix())
        for name,value in records.items():z.writestr('evidence/'+name,json.dumps(value,indent=2))
    (out/'sources.sha256').write_text(hashlib.sha256((out/'sources.zip').read_bytes()).hexdigest())
    print('ARCHIVED',len(records),'records; latest complete method:',report['current'])
    print(json.dumps(report['current_results'],indent=2))

if __name__=='__main__':main()
