"""Verify and preserve the complete eight-by-three official-evaluator matrix."""
from pathlib import Path
import csv,hashlib,json,zipfile

def main():
    root=Path('docs/results/unweighted-sum-full-matrix-v1');root.mkdir(parents=True,exist_ok=True)
    collection=Path('.cache/sum-full-collection.txt').read_text(encoding='utf-8')
    expected=next(s for s in collection.splitlines() if s.startswith('EVIDENCE ')).split()[-1]
    archive=root/'evidence.zip';assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('evidence-manifest.json'))
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
        prefix='unweighted-sum-full-matrix-v1/'
        for name in z.namelist():
            if name.startswith(prefix) and '/' not in name[len(prefix):]:
                target=root/name[len(prefix):]
                if target.suffix in ['.json','.csv']:target.write_bytes(z.read(name))
    report=json.loads((root/'comparison.json').read_text(encoding='utf-8'))
    ks=[1,2,4,8,16,32,64,128];splits=['sketchy_1','sketchy_2','tuberlin']
    assert len(report['results'])==24
    assert {(r['split'],r['k']) for r in report['results']}=={(s,k) for s in splits for k in ks}
    counts={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552),'tuberlin':(2130,27262)}
    for r in report['results']:
        assert (r['queries'],r['gallery'])==counts[r['split']]
        assert r['evaluator']=='unmodified_KD_SBIR' and r['fresh_evaluation'] and r['full_benchmark']
        assert r['beta'] is None and not r['softmax'] and r['aggregation']=='unweighted_sum' and not r['divide_by_k'] and r['vocabulary_size']==601 and r['sketch_residual_weight']==0
        assert not any(r[k] for k in ['wordnet_used','training','gradient','augmentation','gallery_input_to_method','labels_input_to_method'])
        assert (r['map_k'],r['p_k'])==((200,200) if r['split']=='sketchy_2' else (0,100))
    for metric in ['mAP','precision']:
        with (root/(metric+'-matrix-percent.csv')).open(encoding='utf-8',newline='') as f:matrix=list(csv.DictReader(f))
        assert [int(row['k']) for row in matrix]==ks
        for row in matrix:
            for split in splits:
                value=next(r[metric] for r in report['results'] if r['split']==split and r['k']==int(row['k']))
                assert abs(float(row[split])-100*value)<1e-10
    print((root/'mAP-matrix-percent.csv').read_text())
    status=dict(status='complete',official_evaluations=24,all_cells_fresh=True,evidence_sha256=expected,
        verified_archive_entries=len(manifest),strict_zero_shot=False,active_configuration_changed=False)
    (root/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print('VERIFIED',len(manifest),expected)
if __name__=='__main__':main()
