from audit import *
terms=json.loads(Path('prompts.json').read_text());W=list(terms);W0=[x.replace(' ','_')for x in W];D=[];S=[];v=['default','old','part','spatial','last','group'];arms=['short']+[f'{s}_{a}'for s in v[1:] for a in ['q','p','both']]
for k in range(2):
 z=np.load(f'p720{k}.npz');o=np.load(f'../P717/p717{k}.npz');f=np.load(f'fresh{k}.npz');C=f['classes'].tolist();d=z['ap']*100
 assert str(z['bank'])==sha(A/'ids.npz') and np.array_equal(o['idx'],z['idx']) and np.array_equal(o['y'],z['y']) and not set(f['idx'])&set(o['idx']) and int(f['overlap'])==0
 err=np.array([d[i,0]-o['scores'][o['y']==i,0,3].astype('f8').mean()*100 for i in range(len(C))]);print(k,'replay',abs(err).max(),z['checks'],d[:,0].mean(),len(f['idx']));assert abs(err).max()<.02 and max(z['checks'])<.001
 D.append(d);S.append(C)
sel=[];rows=[['name','arm','delta_own','delta_all','delta1','delta2','drawing','photo']];F={}
for h,w in enumerate(W):
 ix=[0,*range(h*15+1,h*15+16)];ds=[x[:,ix]-x[:,0:1] for x in D];own=np.mean([d[c.index(W0[h])]for d,c in zip(ds,S)if W0[h]in c],0);all2=np.stack([d.mean(0) for d in ds]);net=all2.mean(0);u,g=map(int,(own.argmax(),net.argmax()));sel.append([u,g]);print(w,arms[u],round(own[u],3),arms[g],round(net[g],4))
 def phrase(j):return [terms[w][i][(j+2)//3 if j and (j-1)%3 in (i,2) else 0] for i in range(2)]
 F[w]={m:phrase(j) for m,j in [('own',u),('global',g)]}
 for j,n in enumerate(arms):rows.append([w,n,own[j],net[j],*all2[:,j],*phrase(j)])
table(A/'search.csv',rows);s=json.dumps(dict(arms=arms,selection=sel,prompts=F,source=[sha(A/f'p720{k}.npz')for k in range(2)]),indent=1);p=A/'freeze.json';assert not p.exists() or p.read_text()==s;p.write_text(s);print(sha(p))
