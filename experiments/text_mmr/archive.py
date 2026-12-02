"""Verify downloaded evidence bytes and preserve the completed experiment."""
from pathlib import Path
import hashlib,json,zipfile

def main():
    output=Path('docs/results/text-mmr-fixed-v1');output.mkdir(parents=True,exist_ok=True)
    receipt=Path('.cache/collection.txt').read_text(encoding='utf-8')
    expected=next(line for line in receipt.splitlines() if line.startswith('EVIDENCE ')).split()[-1]
    archive=output/'evidence.zip';assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('evidence-manifest.json'))
        assert all(hashlib.sha256(z.read(name)).hexdigest()==value for name,value in manifest.items())
        prefix='text-mmr-fixed-v1/'
        for name in z.namelist():
            if name.startswith(prefix) and '/' not in name[len(prefix):]:
                path=output/name[len(prefix):]
                if path.suffix in ['.json','.csv','.png','.pdf']:path.write_bytes(z.read(name))
    report=json.loads((output/'comparison.json').read_text(encoding='utf-8'))
    counts={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552),'tuberlin':(2130,27262)}
    assert len(report['results'])==3
    for row in report['results']:
        assert (row['queries'],row['gallery'])==counts[row['split']]
        assert row['full_benchmark'] and row['official_evaluator'] and row['control_exact']
        assert row['query_batch_independent'] and row['query_order_independent']
        assert not any(row[k] for k in ['gallery_input_to_method','labels_input_to_method','training','gradient','wordnet','softmax'])
        assert row['vocabulary_size']==601 and row['k']==8 and row['residual']==0
        assert row['lambda_fixed_before_evaluation']==0.7
        print(row['split'],row['mAP'],row['precision'],row['delta_mAP'],row['diagnostics']['text_statistics'])
    (output/'status.json').write_text(json.dumps(dict(status='complete',evidence_sha256=expected,
        verified_archive_entries=len(manifest),full_benchmark=True,baseline_unchanged=True,
        claim='exploratory fixed configuration with independent query inference'),indent=2),encoding='utf-8')
    print('VERIFIED',len(manifest),expected)
if __name__=='__main__':main()
