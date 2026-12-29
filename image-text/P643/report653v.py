from audit import *
rows=[['split','part','delta_pp','lo','hi','winning_classes','gross_gain','gross_loss','min_leave_class','max_leave_class']]
for k in (0,1):
 original=np.load(A/f'd653{k}.npz');z=np.load(A/f'd653v{k}.npz');u=np.load(A/f'd652{k}.npz');a=np.load(A/f'd651{k}.npz');x=z['v'][:,:,:9];y=z['y'];q=u['v'][:,[0,5]]
 assert np.isfinite(x).all() and all(np.array_equal(z[t],l[t]) for t in ['idx','y'] for l in [a,u]);assert np.array_equal(x[:,:,8],q[:,:,1]);assert np.array_equal(x[:,:,7],a['v'][:,[0,5],1]) if k==0 else np.array_equal(z['v'][:,:,9],q[:,:,4]);assert np.max(abs(x[:,:,0]-q[:,:,0]))<2e-5
 assert np.array_equal(x,original['v']) and np.array_equal(z['v'][:,:,9],q[:,:,4]);ties=z['v'][:,:,10]>0
 assert ((x[:,:,7]==q[:,:,4])|ties).all();print('changed counts',k,(x[:,:,7]!=q[:,:,4]).sum(0),'total ties',ties.sum(0))
 f,e,h,t,stay,enter,exit,nh,ng=x.transpose(2,1,0);assert np.max(abs(f-e*h-t))<1e-10
 d=lambda s:s[1]-s[0];cover=e.mean(0)*d(h);count=h.mean(0)*d(e);delta=d(f);pieces=[cover,count,stay[1],enter[1],exit[1]]
 assert abs(delta-sum(pieces)).max()<1e-10 and abs(d(t)-sum(pieces[2:])).max()<1e-10
 for label,term in zip(['APall','prefix_order','prefix_coverage','retained_tail','new_tail','left_tail','tail_total','AP200_prefix','cut_tie_effect'],[delta,*pieces,d(t),d(h),q[:,1,3]-q[:,0,3]-d(h)]):
  c=ci(100*term,y);loo=[term[y!=v].mean()*100 for v in np.unique(y)];row=[k+1,label,*c[:4],*c[5:],min(loo),max(loo)];rows.append(row);print(k+1,label,np.round(row[2:],4))
table(A/'results653.csv',rows)
