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
 z=np.load(A/f'axes{k}.npz');assert np.array_equal(alt[:,0],z['idx']) and np.array_equal(z['w'],q['w']) and str(z['qsha'])==str(b['qsha'])
 if arm:
  p=p*np.exp(-z['scale'][arm-1,:,1:,None]*z['axis'][arm-1,:,None,:]);assert np.all(np.isfinite(p))
 common=((a>=0)&(ranks>512)).any(1)&((a>=0)&(ranks>0)&(ranks<=32)).any(1)
 for name,test in [('deep',ranks>512),('top32',(ranks>0)&(ranks<=32))]:
  ok=(a>=0)&test&common[:,None];ix=np.flatnonzero(ok.any(1)[ii[L]]&ok.any(1)[ii[R]]);pos=L[ix];neg=R[ix];score=[]
  for sl in range(0,len(ix),4096):
   def ratios(row):
    t=row[sl:sl+4096];u0=ii[t];return p[u0,:,U[t]]/np.maximum(p[u0,:,V[t]],1e-90),ok[u0]
   aa,va=ratios(pos);bb,vb=ratios(neg);ab=va[:,:,None]&vb[:,None,:];win=aa[:,:,None]>bb[:,None,:];score.append((win&ab).sum((1,2))/ab.sum((1,2)))
  def perquery(w):
   ids=ii[np.r_[pos,neg]];cnt=np.bincount(ids,minlength=n);v=np.bincount(ids,weights=np.tile(w,2),minlength=n);sel=cnt>0;return y[sel],100*v[sel]/cnt[sel]
  yy,orig=perquery(m[pos]>m[neg]);_,change=perquery(np.concatenate(score));row=[k+1,cut,name,len(ix),len(orig),len(set(yy)),orig.mean(),change.mean(),*ci(change-orig,yy)[:3]];print(row[:6],np.round(row[6:],4));rows.append(row)
  if name=='deep':deep=change;g0=yy;ids0=ix;first=orig
  else:
   assert np.array_equal(g0,yy) and np.array_equal(ix,ids0) and np.array_equal(first,orig)
   delta=ci(change-deep,yy)[:3];row=[k+1,cut,'top32_minus_deep',len(ix),len(orig),len(set(yy)),deep.mean(),change.mean(),*delta];print(row[:6],np.round(row[6:],4));rows.append(row)
 return yy,deep,change
rows=[['split','gap','arm','n','deep','top32','delta','lo','hi','reduction','redlo','redhi','specific','slo','shi']]
for k in (0,1):
 for cut in (0,.1):
  for j,arm in enumerate(['raw','true','rotated','other']):
   y,a,b=analysis(k,cut,j);d=b-a
   if j==0:
    y0=y;raw=d;delta=d;z=next(r for r in csv.DictReader(open(A.parent/'P480/results.csv'))if int(r['split'])==k+1 and float(r['cut'])==cut and r['group']=='top32_minus_deep');assert abs(float(z['delta'])-d.mean())<1e-8
   if j==1:delta=d
   assert np.array_equal(y,y0)
   row=[k+1,cut,arm,len(y),a.mean(),b.mean(),*ci(d,y)[:3],*ci(raw-d,y)[:3],*ci(d-delta,y)[:3]];rows.append(row);print('result',*row[:4],np.round(row[4:],4))
table(A/'projection.csv',rows)
