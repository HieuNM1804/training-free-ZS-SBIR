from report import *
meta,z=load();bs=Bootstrap(z['class_ids']);o={}
for j in [2,3,4,6,8,9]:
 c=z['pair_changes'][:,meta['pairs'].index([j,1])].astype(float);t=z['path_data'][:,0,j]
 f,h=c.T[:2];assert np.all(f==t[:,12]) and np.all(h==t[:,13]);r,n,w=t.T[9:12]*100
 ratio=lambda a,b:bs.ci(bs.total(a),bs.total(b));ci=lambda a:bs.ci(bs.total(a));g=f-h;u=c[:,4]-c[:,5]
 np.testing.assert_allclose(r-n+w,100*(z['ap_all'][:,j].astype(float)-z['ap_all'][:,1]),atol=1.e-4)
 assert (u==z['hits200'][:,j].astype(float)-z['hits200'][:,1]).all()
 b={};o[MODES[j]]=b
 for name,l,m in [('1_200',f-c[:,2],h-c[:,3]),('201_1000',c[:,2]-c[:,6],c[:,3]-c[:,7]),('1001_end',c[:,6],c[:,7])]:
  b[name]=dict(fixed=l.sum(),broken=m.sum(),fix_share=ratio(l,f),break_share=ratio(m,h),net_per_query=ci(l-m))
 b.update(net_pairs=ci(g),net_hits=ci(u),new_over_recovered=ratio(n,r),cost_per_break_over_credit_per_fix=n.sum()/h.sum()*f.sum()/r.sum(),common=ci(w),net_ap=ci(r-n+w),positive_net_negative_ap=int(((g>0)&(r-n+w<0)).sum()),positive_net=int((g>0).sum()))
 print(MODES[j],[(a,int(b[a]['fixed']-b[a]['broken']),round(b[a]['fix_share']['mean']*100,2)) for a in ['1_200','201_1000','1001_end']],round(b['cost_per_break_over_credit_per_fix'],3),b['positive_net_negative_ap'],b['positive_net'])
write('rank_price_posthoc.json',o)
