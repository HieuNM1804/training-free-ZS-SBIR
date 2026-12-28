"""Post-hoc paired contrasts on precomputed AP. No encoder or scorer access."""
from matched import Q,g,F,P
from paired import *
f=read();a=g&Q;b=g&~Q
c=lambda v:np.bincount(u,weights=v)
ids=(c(a)>0)&(c(b)>0);y0=y[np.unique(u,return_index=True)[1]][ids];assert ids.sum()==1575
labels,idx=np.unique(y0,return_inverse=True);assert len(labels)==23
W0=W(23);m=W0@np.bincount(idx)
def boot(z):
 t=W0@np.bincount(idx,weights=z)/m
 return np.round([z.mean(),*np.quantile(t,[.025,.975])],5).tolist()
def split_ap(k):
 t=f[k][:,0];return c(t*a)[ids]/c(a)[ids],c(t*b)[ids]/c(b)[ids]
means={k:split_ap(k) for k in ['CLIP','Route','DotR','CosR','DotQFP','CosQFP']}
diff={k:x-z0 for k,(x,z0) in means.items()};h=diff['Route']
res={'gap':{k:boot(t) for k,t in diff.items()},'extra_gap_over_Route':{k:boot(t-h)for k,t in diff.items()},'dot_minus_cos_gap':boot(diff['DotR']-diff['CosR'])}
for k in ('DotR','CosR'):
 t=diff[k]-h;e=f[k][:,2]==0;v=H['q'];x=f[k][:,0];r=~Q&e&g
 res[k]=dict(gain_named=boot(means[k][0]-means['Route'][0]),gain_miss=boot(means[k][1]-means['Route'][1]),abs_gap_change=boot(np.abs(t)),more=int((t>0).sum()),less=int((t<0).sum()),miss_count=int(r.sum()),blank_to_named=dict(fp=int((r&F).sum()),prompt=int((r&v[:,1,1,2]).sum()),txt0=int((r&v[:,1,2,2]).sum())),ap80_miss=int((b&(x>=80)).sum()),fp100=int((e&(f[k[:3]+'QFP'][:,2]>=100)).sum()),raw20=int((e&(f['Route'][:,2]<20)).sum()))
 assert abs(res[k]['gain_named'][0]-res[k]['gain_miss'][0]-res['extra_gap_over_Route'][k][0])<.00002
assert (R/'modes.csv').exists()
(R/'paired_gap.json').write_text(json.dumps(res,indent=2,allow_nan=False));print(json.dumps(res,indent=1))
