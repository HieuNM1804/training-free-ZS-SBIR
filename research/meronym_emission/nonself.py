from pathlib import Path
import json,hashlib
p=Path('/kaggle/working/clip-rank/meronym-emission-audit')
d=json.loads((p/'verification.json').read_text());out={}
for split,record in d['splits'].items():
    out[split]={}
    for name,result in record['results'].items():
        rows=[];qn=0;gn=0
        for row in result['classes']:
            target=row['class_name'].lower().replace('_',' ')
            keep=[i for i,w in enumerate(row['words']) if w.lower().replace('_',' ')!=target]
            q=sum(row['query_counts'][i] for i in keep);g=sum(row['photo_counts'][i] for i in keep)
            qn+=q;gn+=g
            rows.append(dict(class_name=row['class_name'],words=[row['words'][i] for i in keep],query_count=q,photo_count=g))
        out[split][name]=dict(query_fraction=qn/record['total_queries'],photo_fraction=gn/record['total_gallery'],query_count=qn,photo_count=gn,rows=rows)
        print(split,name,qn,gn,out[split][name]['query_fraction'],out[split][name]['photo_fraction'])
(p/'nonself-sensitivity.json').write_text(json.dumps(out,indent=2))
print('SHA256',hashlib.sha256((p/'nonself-sensitivity.json').read_bytes()).hexdigest())