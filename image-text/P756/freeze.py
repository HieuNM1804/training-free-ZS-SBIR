import csv,json,numpy as np
from pathlib import Path
lex=json.loads(Path('bank.json').read_text());ch=[];rows=[]
for j,w in enumerate(lex):
 k=j//4;z=np.load(f'p756{k}.npz');c=z['classes'].tolist().index(w);y=z['y'];a=z['ap'].astype(float)*100;sel=[0]+list(range(4+j*8,10+j*8));ap=a[y==c][:,sel].mean(0);i=int(ap.argmax());ch.append(i);row=[w,i,*ap];print(w,i,np.round(ap,2));rows.append(row)
 assert z['code']==__import__('hashlib').sha256(Path('p756.py').read_bytes()).hexdigest() and sum(y==c)==40
with open('pilot.csv','w',newline='')as f:csv.writer(f).writerows([['word','choice','base','action_q','action_p','action_both','type_q','type_p','type_both'],*rows])
Path('freeze.json').write_text(json.dumps(ch))
