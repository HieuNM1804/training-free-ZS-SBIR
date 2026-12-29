import csv,json,numpy as np
from pathlib import Path
lex=json.loads(Path('bank.json').read_text());ch=[];rows=[]
for j,w in enumerate(lex):
 k=j//4;z=np.load(f'p805{k}.npz');c=z['classes'].tolist().index(w);y=z['y'];a=z['ap'].astype(float)*100;sel=[0]+list(range(4+j*8,10+j*8));ap=a[y==c][:,sel].mean(0);i=int(ap.argmax());ch.append(i);row=[w,i,*ap];print(w,i,np.round(ap,2));rows.append(row)
 assert z['code']==__import__('hashlib').sha256(Path('p805.py').read_bytes()).hexdigest() and sum(y==c)==40
with open('pilot.csv','w',newline='')as f:csv.writer(f).writerows([['word','choice','base','comma_q','comma_p','comma_both','period_q','period_p','period_both'],*rows])
Path('freeze.json').write_text(json.dumps(ch))
