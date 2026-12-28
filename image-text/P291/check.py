from access import *
A=Path(__file__).resolve().parent
root='/kaggle/working/rank288a'
print(remote(f'''d=Path('{root}')
script="""from experiments.one_sketch.evaluate import data,INPUT
from pathlib import Path
for i in [1,2]:
 names=sorted(data.UNSEEN_CLASSES['sketchy_'+str(i)])
 for typ in ['photo','sketch']:
  paths=sorted(map(Path,data.collect_paths(INPUT,names,typ)[0]))
  print(typ,len(paths),[p.name for p in paths[::max(len(paths)//6,1)]])
"""
print(sp.run([sys.executable,'-B','-c',script],cwd=d,capture_output=True,text=True).stdout)'''))
