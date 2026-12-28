from audit import *
P=A.parent
rows=[['ext','group','mincount','n','mean_size','DD_hits','ablation_hits','only_DD','only_ablation','pp','lo','hi','classes_won','C','up','down','unstable_rank','dd_projected','abl_projected']]
for k in (0,1):
 d=P/f'P350/residual350a/{k}';m,y,X=read(d);s=np.asarray(m['indices']);n=len(s)
 T=np.concatenate([np.load(d/f)['tokens'] for f,h in json.loads((d/'checksums.json').read_text())]);V,b,a,z=[np.load(P/f'P{i}/{k}.npz') for i in (351,376,445,448)]
 w=V['w'][y];r=V['r'][np.arange(n),y].astype(int);u=b['ranks'][s,0];H=(T[:,0]==w[:,None]).any(1);assert np.array_equal(w,b['w'][s]) and np.array_equal(y,b['y'][s]) and np.array_equal(H,(r<=32)&(w>=0))
 C=(T[:,1:]==w[:,None,None]).sum((1,2));I=z['sel'];mask=(a['delta'][:,1,0]>1e-12)&(b['ranks'][I,0]>32)&(b['w'][I]>=0);J=I[mask];assert np.array_equal(I,a['sel'])
 D=100*b['scores'][:,k,0].astype(float);gain=D*0;gain[J]=(z['scores'][mask,32].astype(float)*100-D[J]).clip(0)
 for cut in (1,2):
  sizes=[]
  for t in T:
   ids,c=np.unique(t[1:],return_counts=True);sizes.append(32+sum((c>=cut)&~np.isin(ids,t[0])))
  size=np.array(sizes);Abl=H|(C>=cut);base=(r<=size)&(w>=0);flip=base!=((w>=0)&(u<=size))
  for role,g in [('outside',(r>32)&(w>=0)),('miss32',b['ranks'][s].min(1)>32),('P448',np.isin(s,J))]:
   row=[k+1,role,cut,g.sum(),size[g].mean(),sum(base&g),sum(Abl&g),sum(g&base&~Abl),sum(g&Abl&~base),*ci((Abl.astype(int)-base)[g]*100,y[g]),sum(g&flip),*[D[s].mean()+(gain[s]*d).mean() for d in (base,Abl)]];rows.append(row);print(*row[:4],np.round(row[4:12],3),np.round(row[-3:],4))
table(A/'budget.csv',rows)
