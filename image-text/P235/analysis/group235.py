from paired import *
from matched import g,Q,P
f=read();a=f['DotR'];b=f['CosR'];diff=a[:,0]-b[:,0];r=a[:,2]==0;e=b[:,2]==0
more={}
for tag,m in [('only_sketch',g&~Q&P),('only_source',g&Q&~P),('both_missing',g&~Q&~P),('both_named',g&Q&P),('other',~g),('new_blank',r&~e),('rescued',e&~r),('both_blank',e&r),('both_have_hits',~(e|r))]:
 more[tag]=dict(n=int(m.sum()),mean_delta=float(diff[m].mean()),contribution=ci(diff*m),dot_better=int((diff[m]>0).sum()),dot_lower=int((diff[m]<0).sum()))
assert all(abs(sum(t['contribution'][0] for t in parts)-diff.mean())<.0001 for parts in [list(more.values())[:5],list(more.values())[5:]])
assert json.loads((R/'dot_by_group.json').read_text())==more
