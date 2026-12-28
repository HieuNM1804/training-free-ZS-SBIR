from audit import *
import runpy,base64,importlib.util,collections
cp=Path(importlib.util.find_spec('clip').origin).parent
T=runpy.run_path(str(cp/'simple_tokenizer.py'))['SimpleTokenizer']()
ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode((A/'paths.py').read_text().split("IDBITS='")[1].split("'")[0]),np.uint8)))
text=np.array([T.decode([int(i)]).strip() for i in ids]);assert len(text)==32875
rows=[['split','class','n','n_recover','base','best','same_name','best_rank','dominant','count','frequency']]
for k in (0,1):
 p=A/f'support279a/{k}'
 if not(p/'checksums.json').exists():continue
 m,y,x=read(p);tk=np.concatenate([np.load(p/f)['tokens']for f,h in json.loads((p/'checksums.json').read_text())]);b=x[:,1,0];v=x[:,5:,0];j=v.argmax(1);o=v.max(1);rec=o>b+20;w=text[tk[np.arange(len(j)),j]];yname=np.array(m['names'])[y]
 print(k+1,'recover',sum(rec),'exact',sum(rec&(w==yname)),'rank',np.median(j[rec]+1),'different',len(set(w[rec])))
 for c in np.argsort(np.bincount(y,o-b))[::-1]:
  I=y==c;s=I&rec;top=collections.Counter(w[s]).most_common(6);popular,n=top[0]if top else ('',0);r=[k+1,m['names'][c],I.sum(),s.sum(),b[I].mean(),o[I].mean(),(w[s]==yname[s]).sum(),np.median(1+j[s]) if any(s) else 0,popular,n,' '.join(f'{t}={q}' for t,q in top)];rows.append(r)
  if sum(s)>10:print(r[1],r[3],r[6],r[-1])
 print('global',collections.Counter(w[rec]).most_common(6));print('misses',[(yname[i],text[tk[i,0]],w[i],round(b[i]),round(o[i]))for i in np.argsort(o-b)[-6:]])
if len(rows)>1:table(A/'winner.csv',rows)
