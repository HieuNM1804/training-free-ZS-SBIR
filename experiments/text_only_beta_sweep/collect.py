"""Save and validate a completed bridge export; no local inference."""
from pathlib import Path
import hashlib,json,sys,csv

def main(result_path):
    root=Path(__file__).resolve().parents[2]
    result=json.loads(Path(result_path).read_text(encoding='utf-8-sig'))
    texts=[i.get('data','') for o in result.get('outputs',[]) for i in o.get('items',[]) if i.get('encoding')=='utf8']
    line=next(line for text in texts for line in text.splitlines() if line.startswith('ARCHIVE_JSON '))
    archive=json.loads(line.removeprefix('ARCHIVE_JSON '))
    out=root/'docs/results/text-only-beta-sweep-v1';out.mkdir(parents=True,exist_ok=True)
    for name,text in archive['files'].items():
        assert Path(name).name==name
        assert hashlib.sha256(text.encode()).hexdigest()==archive['sha256'][name]
        (out/name).write_bytes(text.encode())
    (out/'manifest.json').write_text(json.dumps(archive['sha256'],indent=2))
    validation=json.loads((out/'validation.json').read_text())
    assert validation['transport_attributes_absent']
    assert validation['independent_fixed_text_bank_reconstruction']
    assert len(validation['checks'])==60
    assert max(r['text_bank_reconstruction_error'] for r in validation['checks'])<1e-6
    betas=[2.+98.*i/19 for i in range(20)];splits=['sketchy_1','sketchy_2','tuberlin']
    refs={r['split']:r for r in json.loads((root/'baselines/text601_k8_sum/reference-results.json').read_text())}
    rows=[]
    for index,beta in enumerate(betas):
        row={'beta':beta}
        for split in splits:
            r=json.loads((out/f'{split}-b{index:02d}.json').read_text())
            assert r['k']==8 and r['split']==split and r['full_benchmark']
            assert r['beta']==beta and r['beta_index']==index and r['weight_sum']==1 and r['transport_weight']==0 and r['text_only']
            assert r['batch_error']<1e-6 and r['source_sha256']==archive['sha256']['run.py']
            for key in ['coverage','queries','gallery','protocol','map_k','p_k']:
                assert r[key]==refs[split][key],(split,key)
            assert 0<=r['mAP']<=1
            row[split]=r['mAP']*100
        rows.append(row)
    with (out/'table.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['beta']+splits);writer.writeheader();writer.writerows(rows)
    table='| beta | Sketchy Ext1 mAP (%) | Sketchy Ext2 mAP@200 (%) | TU-Berlin mAP (%) |\n|---:|---:|---:|---:|\n'
    table+='\n'.join('| '+f"{r['beta']:.6f}"+' | '+' | '.join(f'{r[s]:.4f}' for s in splits)+' |' for r in rows)
    report='Full benchmark; softmax(beta*cosine) over fixed top-k=8. beta_i=2+98*i/19, i=0,...,19; no rounding in computation.\n\n'+table+'\n\n601-word baseline semantic selection and text output transform retained. Text weight 1; transport weight 0. Query formed exclusively from selected text vectors. Sketch only selects text and determines softmax weights. No transport matrices accessible in query model. No WordNet, final sketch residual, training, or augmentation. Official KD-SBIR splits and evaluator. User-requested unseen sweep, not untouched-test selection.\n'
    (out/'report.md').write_text(report)
    print(report)
    print('VALIDATED',len(rows)*len(splits),'full evaluations')

if __name__=='__main__':main(sys.argv[1])
