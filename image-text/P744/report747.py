from audit import *
r=[['subset','space','mode','measure','contrast','n','effect','lo','hi','wins','nc','meanloggap']];s=np.zeros((7,83,2,4,2,2));n=np.zeros((7,83));gap=np.zeros_like(n)
for k,h in enumerate(['5bec9b289e7b47b7867d44cd3f98092b0665f1987be2c5405d6d0f5b136128fc','cc4fe90fed8590d5a9662f08f64089ec2ea23e742f37c8b35317b3fa8ca22438']):
 f=A/f'p747{k}.npz';assert sha(f)==h;z=np.load(f);u=np.load(f'p746{k}.npz');I=z['ids'];assert np.array_equal(I,u['ids']) and np.array_equal(z['hashes'],u['hashes']) and z['err']<5e-5 and np.array_equal(z['n'][3],u['n'][1]);s[:,I]=z['v'];n[:,I]=z['n'];gap[:,I]=z['gap']
for x in [s,n,gap]:assert np.isfinite(x).all() and np.allclose(x[0],x[1]+x[2]) and np.allclose(x[0],x[3]+x[4])
assert (n[0]==480).all() and (n[-1]==32).all();idx=np.random.default_rng(42).integers(83,size=(10000,83))
for i,group in enumerate(['all','wrong_above','wrong_below','bracket','outside','immediate_above','source']):
 N=n[i];b=N[idx].sum(1);assert b.min()>0
 for a,name in enumerate(['image','text']):
  for j,mode in enumerate(['single','pair']):
   for l,measure in enumerate(['contrast','win']):
    lo,hi,sh,full=s[i,:,a,:,j,l].T
    for key,d in [('high',hi),('low',lo),('shuffle',sh),('high-low',hi-lo),('high-shuffle',hi-sh)]:
     z=d[idx].sum(1)/b;row=[group,name,mode,measure,key,int(N.sum()),d.sum()/N.sum(),*np.percentile(z,[2.5,97.5]),int((d>(N*.5 if measure=='win' and '-' not in key else 0)).sum()),int((N>0).sum()),gap[i].sum()/N.sum()];r.append(row)
     if name=='text' and mode=='single' and measure=='win' and key in ('high','high-shuffle'): print(group,key,row[5],np.round(row[6:9],5),row[9])
table(A/'results747.csv',r)
