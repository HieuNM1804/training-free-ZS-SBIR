from audit import *
# Each directed observation has weight 1 / (number of conflicts involving its anchor).
def analysis(k,cut,arm):
 q,z,old,rr=[np.load(A.parent/f'P{n}/{f}.npz') for n,f in [(301,str(k)),(302,str(k)),(340,f'{k}_1'),(289,f'{k}/rank289')]];b=np.load(A.parent/f'P478/top{k}.npz');sel=rr['q']>512
 assert np.array_equal(b['h'],q['h']) and np.array_equal(z['y'],q['y'])
 y=q['y'][sel];n=len(y);h=q['h'][sel];prob=b['p'][sel].astype('f8');assert np.array_equal(y,old['y'])
 i,j=np.triu_indices(32,1);ok=~np.isin(h,q['w']);a=z['ap'][:,h,y[:,None]].astype(float);d=a[:,:,i]-a[:,:,j]
 ii,jj=np.where(ok[:,i]&ok[:,j]&(d[0]*d[1]>0)&(abs(d).min(0)>=cut))
 u=i[jj];v=j[jj];swap=h[ii,u]>h[ii,v];U=np.where(swap,v,u);V=np.where(swap,u,v)
 code=h[ii,U]*32875+h[ii,V];sg=np.sign(d[0,ii,jj])*np.where(swap,-1,1);m=prob[ii,U]/prob[ii,V];rank=V-U
 keys,loc=np.unique(code,return_inverse=True);idx=np.argsort(loc);ct=np.bincount(loc);start=ct.cumsum()-ct;pos=np.bincount(loc,weights=(sg>0));groups=np.flatnonzero((pos>0)&(pos<ct))
 lu=[];lv=[]
 for g in groups:
  r=idx[start[g]:start[g]+ct[g]];a1=r[sg[r]>0];a2=r[sg[r]<0];lu.append(np.repeat(a1,len(a2)));lv.append(np.tile(a2,len(a1)))
 L=np.concatenate(lu);R=np.concatenate(lv);assert np.all(y[ii[L]]!=y[ii[R]])
 l=np.r_[L,R];r=np.r_[R,L];who=ii[l];other=y[ii[r]];weight=np.bincount(who,minlength=n);keep=weight>0
 feasible=(m[l]-m[r])*sg[l]>0;tie=m[l]==m[r];joint=.5+.5*np.sign((rank[l]-rank[r])*sg[l]);correct=(rank[l]*sg[l]>0)
 def avg(v):return np.bincount(who,weights=v,minlength=n)[keep]/weight[keep]*100
 if not cut:
  prior=old['counts'].sum(1);assert np.array_equal(weight,prior[:,0]);assert np.allclose(avg(2*joint),100*prior[keep,1]/weight[keep]);assert np.allclose(avg(correct),100*prior[keep,2]/weight[keep])
 ids=A.parent/f'P479/ids{k}.npz';s=np.load(A.parent/f'P479/sib{k}.npz');src=np.load(A.parent/f'P291/source{k}.npz');alt=np.load(ids)['alt'].astype(int);p=s['p'].astype(float)
 assert str(s['sha'])==sha(ids) and np.array_equal(alt[:,0],np.flatnonzero(sel)) and np.array_equal(p[:,0],prob)
 assert np.all((alt<0)|(src['src'][alt]==src['src'][alt[:,:1]]));assert not np.any(alt[:,1:]==alt[:,:1]);assert np.array_equal(src['y'],q['y'])
 print('P478',k,cut,avg(feasible).mean(),len(L));rows=[];a=alt[:,1:];p=p[:,1:];ranks=rr['q'][a]
 z=np.load(A.parent/f'P481/axes{k}.npz');assert np.array_equal(alt[:,0],z['idx']) and np.array_equal(z['w'],q['w']) and str(z['qsha'])==str(b['qsha'])
 if arm:
  p=p*np.exp(-z['scale'][arm-1,:,1:,None]*z['axis'][arm-1,:,None,:]);assert np.all(np.isfinite(p))
 v=np.load(A/f'cross{k}.npz');assert str(v['qsha'])==str(z['qsha']);u,l,r=v['u'],v['l'],v['r'];assert np.max(abs(z['scale'][0][alt>=0]-v['scale'][alt[alt>=0]]))<1e-8
 assert np.all((ranks[u,l-1]<=32)&(ranks[u,r-1]>512)&(l>0)&(r>0));valid=(v['H']<=32)&(v['L']>512)
 freq=np.zeros((2,*a.shape));np.add.at(freq[0],(u[valid],r[valid]-1),1);np.add.at(freq[1],(u[valid],l[valid]-1),1)
 common=((a>=0)&(ranks>512)).any(1)&((a>=0)&(ranks>0)&(ranks<=32)).any(1)
 for name,test in [('deep',ranks>512),('top32',(ranks>0)&(ranks<=32))]:
  ok=freq[int(name=='top32')];assert not np.any((ok>0)&~((a>=0)&test&common[:,None]));ix=np.flatnonzero(ok.any(1)[ii[L]]&ok.any(1)[ii[R]]);pos=L[ix];neg=R[ix];score=[]
  from collections import defaultdict
  pairs=defaultdict(list)
  for ix0,b0 in zip(u[valid],(l if name=='top32' else r)[valid]-1):pairs[ix0].append(b0)
  for t1,t2 in zip(pos,neg):
   i1,i2=ii[t1],ii[t2];assert U[t1]!=V[t1]
   x1=p[i1,pairs[i1],U[t1]]/p[i1,pairs[i1],V[t1]];x2=p[i2,pairs[i2],U[t2]]/p[i2,pairs[i2],V[t2]]
   score.append((x1[:,None]>x2).mean())
  ids0=np.r_[ii[pos],ii[neg]];cnt=np.bincount(ids0);by=np.bincount(ids0,np.tile(score,2));avg0=100*np.mean(by[cnt>0]/cnt[cnt>0])
  row=next(row for row in csv.DictReader(open(A/'cross.csv'))if int(row['split'])==k+1 and float(row['gap'])==cut and int(row['remove'])==arm)
  ref=float(row['deep'if name=='deep'else 'high']);assert abs(ref-avg0)<1e-8;print(k,cut,arm,name,round(avg0,5))
for k in [0,1]:
 for cut in (0,.1):
  for arm in [0,1]:analysis(k,cut,arm)
