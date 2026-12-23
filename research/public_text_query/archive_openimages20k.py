"""Verify byte-level evidence and record completed 20k vocabulary results."""
from pathlib import Path
import hashlib,json,zipfile

def main():
    root=Path('docs/results/rotation-openimages20k-full-v1');root.mkdir(parents=True,exist_ok=True)
    collection=Path('.cache/openimages20k-collection.txt').read_text(encoding='utf-8')
    expected=next(s for s in collection.splitlines() if s.startswith('EVIDENCE ')).split()[-1]
    archive=root/'evidence.zip';assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('evidence-manifest.json'))
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
        prefix='rotation-openimages20k-full-v1/'
        report=json.loads(z.read(prefix+'comparison.json'))
        for name in ['comparison.json','construction.json','sketchy_1.json','sketchy_2.json','tuberlin.json','pipeline.json','source-manifest.json','revision.json','words.json','vocabulary-provenance.json']:
            (root/name).write_bytes(z.read(prefix+name))
    counts={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552),'tuberlin':(2130,27262)}
    for run in report['results']:
        assert (run['queries'],run['gallery'])==counts[run['split']]
        assert run['full_benchmark'] and run['control_metrics_exact']
        assert not run['gallery_input_to_method'] and not run['labels_input_to_method']
        assert not run['training'] and not run['gradient']
        build=run['construction']
        assert build['vocabulary_size']==20000 and not build['wordnet_used']
        assert build['all_geometry_recomputed'] and build['sketch_residual_weight']==0
        assert build['posterior_k']==32 and not build['hyperparameters_retuned']
        prior=json.loads((Path('docs/results/rotation-no-wordnet-full-v1')/(run['split']+'.json')).read_text(encoding='utf-8'))
        reference=next(row for row in prior['results'] if row['residual']==0.0)
        assert run['control_mAP']==reference['mAP'] and run['control_precision']==reference['precision']
        assert abs(run['mAP']-run['control_mAP']-run['delta_mAP'])<1e-12
        print(run['split'],'mAP',round(100*run['mAP'],4),'P',round(100*run['precision'],4),'delta_pp',round(100*run['delta_mAP'],4))
    status=dict(status='complete',full_benchmark=True,evidence_sha256=expected,
        verified_archive_entries=len(manifest),vocabulary_size=20000,wordnet_used=False,
        benchmark_exposure='exploratory, previously observed test benchmarks',
        published_sota_reproduction=None,comparison='comparison.json')
    (root/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print('VERIFIED',len(manifest),expected)

if __name__=='__main__':main()
