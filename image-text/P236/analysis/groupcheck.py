import sys,hashlib,json,os
from pathlib import Path
from experiments.one_sketch.evaluate import data,INPUT
sets=[sorted(data.UNSEEN_CLASSES['sketchy_'+str(k)])for k in (1,2)]
groups=sorted(set(sets[0])&set(sets[1]));sha=lambda ps:hashlib.sha256('\n'.join(p.relative_to(INPUT).as_posix()for p in ps).encode()).hexdigest()
res=[]
for names in sets:
 row={}
 for u in ['sketch','photo']:
  ps=sorted(map(Path,data.collect_paths(INPUT,names,u)[0]));obj={}
  for g in groups:
   same=[p for p in ps if p.parent.name==g];obj[g]=[len(same),sha(same)]
  row[u]=[sha(ps),obj]
 res.append(row)
print(json.dumps(res))