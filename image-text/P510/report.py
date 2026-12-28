from audit import *
rows=[['target','class','n','first','within','cross','agreement','regret','delta_first']];log=[]
for k in [0,1]:
 a,b=[np.load(A.parent/f'P301/{j}.npz') for j in [k,1-k]];p,q=[np.load(A.parent/f'P302/{j}.npz') for j in [k,1-k]];y=a['y'];names=json.loads((A.parent/f'P350/residual350a/{k}/done.json').read_text())['names'];w=a['w'][y];src={word:i for i,word in enumerate(b['w']) if word>=0};ok=np.isin(w,list(src));r=y[ok];v=w[ok];h=a['h'][ok];u=np.array([src[x]for x in v]);j=np.arange(len(h));f=(h!=v[:,None]).argmax(1);assert np.array_equal(y,p['y']);out=[]
 for t in [0,1]:
  targets=p['ap'][1-t,h,r[:,None]];winners=[np.where(h!=v[:,None],ap,-1).argmax(1)for ap in [p['ap'][t,h,r[:,None]],q['ap'][t,h,u[:,None]]]];x,z=winners;assert (h[j,x]!=v).all()and(h[j,z]!=v).all();out.append(np.stack([targets[j,f],targets[j,x],targets[j,z],x==z],1))
 m=np.mean(out,0,dtype='f8')*100
 for c in [*np.unique(r),-1]:
  mask=r==c if c>=0 else r>=0;v0,v1,v2,v3=m[mask].mean(0);row=[k+1,names[c] if c>=0 else 'all',mask.sum(),v0,v1,v2,v3,v1-v2,v2-v0];rows.append(row);print(*row[:3],np.round(row[3:],3))
 for tag,z in [('vs-first',m[:,2]-m[:,0]),('vs-within',m[:,2]-m[:,1])]:log.append([k+1,tag,*ci(z,r)[:3]])
table(A/'transfer.csv',rows);table(A/'effects.csv',[['ext','contrast','avg','lo','hi'],*log]);print(log)
