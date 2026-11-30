from pathlib import Path
import json,hashlib,zipfile
import numpy as np
import torch
from relations import mapping
P=Path('/kaggle/working/clip-rank');O=P/'meronym-emission-audit'
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
source=P/'categorical-concept-control/emission-audit.json'
original=json.loads(source.read_text());words=json.loads((P/'words.json').read_text())
assert len(words)==601;reports={}
for split,data in original.items():
    q=np.array(data['query_counts']);g=np.array(data['photo_counts']);classes=data['classes'];n=len(classes)
    assert q.shape==g.shape==(n,601) and (q>=0).all() and (g>=0).all()
    result={};bootstrap=np.random.default_rng(42).integers(n,size=(2000,n))
    for all_senses in [False,True]:
        for inherited in [False,True]:
            name=('all' if all_senses else 'first')+('_inherited' if inherited else '_direct')
            rows=mapping(words,classes,all_senses,inherited);qc=[];gc=[]
            for i,row in enumerate(rows):
                ids=row['indices'];a=int(q[i,ids].sum());b=int(g[i,ids].sum())
                qc.append(a);gc.append(b)
                row.update(query_counts=q[i,ids].tolist(),photo_counts=g[i,ids].tolist(),query_fraction=a/int(q[i].sum()),photo_fraction=b/int(g[i].sum()))
            qf=np.array(qc)/q.sum(1);gf=np.array(gc)/g.sum(1);delta=qf-gf
            assert (qf>=0).all() and (qf<=1).all() and (gf>=0).all() and (gf<=1).all()
            summary=dict(mapped_classes=sum(bool(r['synsets']) for r in rows),classes_with_part_words=sum(bool(r['indices']) for r in rows),query_fraction=float(sum(qc)/q.sum()),photo_fraction=float(sum(gc)/g.sum()),macro_query=float(qf.mean()),macro_photo=float(gf.mean()),macro_difference=float(delta.mean()),difference_ci95=np.quantile(delta[bootstrap].mean(1),[.025,.975]).tolist())
            result[name]=dict(summary=summary,classes=rows);print(split,name,json.dumps(summary),flush=True)
    reports[split]=dict(results=result,total_queries=int(q.sum()),total_gallery=int(g.sum()))
report=dict(splits=reports,label_assisted=True,retrieval_method=False,training=False,gradients=False)
report['input_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
report['words_sha256']=hashlib.sha256((P/'words.json').read_bytes()).hexdigest()
report['sources']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')}
(O/'verification.json').write_text(json.dumps(report,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.suffix in ['.py','.json']:z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();print('EXPORT',json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())))
