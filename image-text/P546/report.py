from audit import *
rows=[['ext','group','n','pool','measure','mean','lo','hi','wins','C','gain','loss']]
for k in range(2):
 a=np.load(A.parent/f'P540/terms{k}.npz');y=a['y'];src=np.load(A.parent/f'P291/source{k}.npz');idx=a['idx'];assert np.array_equal(y,src['y'][idx]);s=src['src'][idx];h=a['proposals'];w=a['w'];p=a['v'][:,:2,0,1:].astype(float)*100;dd=a['v'][:,:2,0,0].mean(1)*100
 f=np.load(A.parent/f'P302/{k}.npz');assert np.array_equal(a['side'],f['group']) and np.array_equal(y,f['y'][idx]);ap=f['ap'].astype(float)*100
 D=[dict(zip(t,range(len(t))))for t in h];Y=[];V=[];count=[]
 for i,t in enumerate(h):
  shared=h[:,0]==t[0];J=np.where(shared&(y==y[i])&(s!=s[i]))[0];L=np.where(shared&(y!=y[i]))[0];effects=[]
  for j in J:
   for l in L:
    z=sorted((D[i].keys() & D[j].keys() & D[l].keys())-{w[i],w[l]})
    if len(z)<3:continue
    A0,B,C=[p[q][:,[D[q][u]for u in z]]for q in [i,j,l]]
    def transfer(q):return np.mean([A0[1-b,q[b].argmax()]for b in [0,1]])
    T=ap[:,z,y[i]];U=ap[:,z,y[l]];b=transfer(B);c=transfer(C);r=transfer(T);t=transfer(U)
    effects.append([len(z),A0.mean(),transfer(A0),b,c,dd[i],r,t,b-r,c-t,(b-c)-(r-t)])
  if effects:V.append(np.mean(effects,0));Y.append(i);count.append(len(effects))
 M=np.array(V);Y=np.array(Y);n=len(Y);print(k+1,'anchors',n,'triples',sum(count),'classes',np.unique(y[Y]).size);ref=np.load(A.parent/f'P545/group{k}.npz');assert np.array_equal(Y,ref['idx']) and np.allclose(M[:,:6],ref['values']) and np.array_equal(count,ref['count']);size,u,x,t,b,d,r,o,ds,do,inter=M.T
 for tag,r in [('wordSame',r),('wordOther',o),('same-wordSame',ds),('other-wordOther',do),('interaction',inter),('uniform',u),('self',x),('same',t),('other',b),('DD',d),('same-uniform',t-u),('same-other',t-b),('self-same',x-t),('same-DD',t-d)]:
  row=[k+1,'triples',n,size.mean(),tag,*ci(r,y[Y])];rows.append(row);print(tag,np.round(row[5:8],3))
 np.savez_compressed(A/f'group{k}.npz',idx=Y,values=M,count=count)
table(A/'transfer.csv',rows)
