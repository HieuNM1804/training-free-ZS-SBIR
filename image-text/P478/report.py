from audit import *
# Each directed observation has weight 1 / (number of conflicts involving its anchor).
def analysis(k,cut):
 q,z,old,rr=[np.load(A.parent/f'P{n}/{f}.npz') for n,f in [(301,str(k)),(302,str(k)),(340,f'{k}_1'),(289,f'{k}/rank289')]];b=np.load(A/f'top{k}.npz');sel=rr['q']>512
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
 from solve import shared_threshold
 opt,brute=shared_threshold(ii,loc,sg,m,weight,groups,idx,start,ct)
 J=avg(feasible);D=avg(joint);c=ci(J,y[keep]);d=ci(J-D,y[keep]);assert opt[0]<=c[0]+1e-7 and opt[0]>=opt[2]-1e-7 and opt[1]>=opt[3]-1e-7
 LOO=[]
 for cl in np.unique(y[keep]):
  t=(y[who]!=cl)&(other!=cl);ww=np.bincount(who[t],minlength=n);lo=np.bincount(who[t],weights=feasible[t],minlength=n);valid=ww>0
  if valid.any():LOO.append(100*np.mean(lo[valid]/ww[valid]))
 row=[k+1,cut,int(keep.sum()),len(set(y[keep])),len(groups),len(L),D.mean(),*c[:3],*d[:3],min(LOO),max(LOO),*opt,avg(tie).mean(),brute];print(*row[:6],np.round(row[6:],5));return row
if __name__=='__main__':
 rows=[['split','gap','anchors','classes','words','conflicts','rank','feasible','lo','hi','over_rank','lo_delta','hi_delta','loo_min','loo_max','both_opt','one_opt','both_before','one_before','ties','brute_tests']]
 for k in [0,1]:
  for cut in [0,.1]:rows.append(analysis(k,cut))
 table(A/'bounds.csv',rows)
