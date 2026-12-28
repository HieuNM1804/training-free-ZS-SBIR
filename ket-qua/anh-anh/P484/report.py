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
 v=np.load(A.parent/f'P482/cross{k}.npz');assert str(v['qsha'])==str(z['qsha']);u,l,r=v['u'],v['l'],v['r'];assert np.max(abs(z['scale'][0][alt>=0]-v['scale'][alt[alt>=0]]))<1e-8
 assert np.all((ranks[u,l-1]<=32)&(ranks[u,r-1]>512)&(l>0)&(r>0));valid=(v['H']<=32)&(v['L']>512)
 freq=np.zeros((2,*a.shape));np.add.at(freq[0],(u[valid],r[valid]-1),1);np.add.at(freq[1],(u[valid],l[valid]-1),1)
 t=np.load(A/f'terms{k}.npz');idx=t['idx'];assert str(t['qsha'])==str(b['qsha']) and np.array_equal(idx,np.flatnonzero(freq[0].sum(1))) and np.array_equal(freq[0].sum(1),freq[1].sum(1))
 wt=freq[1]-freq[0];z0=(wt[:,:,None]*np.log(p.clip(min=1e-90))).sum(1)/np.maximum(1,freq[0].sum(1))[:,None]
 z1=t['terms'].astype(float);expected=z1.sum(1) if arm else t['raw'];e=z0[idx]-expected;err=np.ptp(e,axis=1).max();print('margin error',err);assert err<.001
 if not arm:return []
 q0=np.zeros((n,5,32));q0[idx]=z1;keep=freq[0].sum(1)>0;mask=keep[ii[np.r_[L,R]]]&keep[ii[np.r_[R,L]]];a1=np.r_[L,R][mask];a2=np.r_[R,L][mask];i1=ii[a1];i2=ii[a2]
 def margin(j):return q0[ii[j],:,U[j]]-q0[ii[j],:,V[j]]
 d=(margin(a1)-margin(a2))*sg[a1,None];ct=np.bincount(i1,minlength=n);sel=ct>0;out=np.zeros((n,5));np.add.at(out,i1,d);d=out[sel]/ct[sel,None];ref=next(z for z in csv.DictReader(open(A.parent/'P482/cross.csv'))if int(z['split'])==k+1 and int(z['remove'])==1 and float(z['gap'])==cut)
 assert int(ref['anchors'])==len(d) and int(ref['conflicts'])*2==len(i1)
 for tag,g in zip(['cls','mean','att','mlp','bias','total'],[*d.T,d.sum(1)]):
  row=[k+1,cut,tag,len(d),len(i1)//2,*ci(g,y[sel])[:3],g.mean()/d.sum(1).mean(),err,float(t['err'])];rows.append(row);print(tag,np.round(row[5:9],5))
 return rows
out=[['split','gap','term','n','pairs','mean','lo','hi','share','logit_maxerr','encoder_maxerr']]
for k in (0,1):
 for gap in (0,.1):
  analysis(k,gap,0);out.extend(analysis(k,gap,1))
table(A/'parts.csv',out)
