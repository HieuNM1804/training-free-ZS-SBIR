from audit import *
rows=[['ext','group','n','pool','measure','mean','lo','hi','wins','C','gain','loss']]
for k in range(2):
 a=np.load(A.parent/f'P540/terms{k}.npz');y=a['y'];src=np.load(A.parent/f'P291/source{k}.npz');idx=a['idx'];assert np.array_equal(y,src['y'][idx]);s=src['src'][idx];h=a['proposals'];w=a['w'];p=a['v'][:,:2,0,1:].astype(float)*100;dd=a['v'][:,:2,0,0].mean(1)*100
 D=[dict(zip(t,range(len(t))))for t in h];Y=[];V=[];count=[]
 for i,t in enumerate(h):
  shared=h[:,0]==t[0];J=np.where(shared&(y==y[i])&(s!=s[i]))[0];L=np.where(shared&(y!=y[i]))[0];effects=[]
  for j in J:
   for l in L:
    z=sorted((D[i].keys() & D[j].keys() & D[l].keys())-{w[i],w[l]})
    if len(z)<3:continue
    A0,B,C=[p[q][:,[D[q][u]for u in z]]for q in [i,j,l]]
    def transfer(q):return np.mean([A0[1-b,q[b].argmax()]for b in [0,1]])
    effects.append([len(z),A0.mean(),transfer(A0),transfer(B),transfer(C),dd[i]])
  if effects:V.append(np.mean(effects,0));Y.append(i);count.append(len(effects))
 M=np.array(V);Y=np.array(Y);n=len(Y);print(k+1,'anchors',n,'triples',sum(count),'classes',np.unique(y[Y]).size);size,u,x,t,b,d=M.T
 for tag,r in [('uniform',u),('self',x),('same',t),('other',b),('DD',d),('same-uniform',t-u),('same-other',t-b),('self-same',x-t),('same-DD',t-d)]:
  row=[k+1,'triples',n,size.mean(),tag,*ci(r,y[Y])];rows.append(row);print(tag,np.round(row[5:8],3))
 np.savez_compressed(A/f'group{k}.npz',idx=Y,values=M,count=count)
table(A/'transfer.csv',rows)
