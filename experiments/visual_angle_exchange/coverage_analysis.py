from report import *
meta,z=load();bs=Bootstrap(z['class_ids']);stats=lambda v:bs.ci(bs.total(v));x=z['path_data'][:,3:];sel=x[:,0,1,3]>0;u=x[:,0,1,11]>0;w=x[:,0,1,12];out={};print('eligible',sel.sum(),u.sum(),w.sum(),x[:,0,1,11].sum());assert (sel<=u).all()
for k,row in read(D/'decision.json')['comparisons'].items():
 i,j=[MODES.index(l) for l in k.split('-')];q=out[k]={};a=x[:,:,i]-x[:,:,j];a[:, :,3:6]*=100
 for h,n in enumerate(['front','middle','late']):
  a0=100*(x[:,h,i]-x[:,h,j]);q[n]=dict(covered=int((x[:,h,1,3]>0).sum()),positives=int(x[:,h,1,11].sum()),eligible=int(x[:,h,1,12].sum()),matched=stats(a0[:,4]-a0[:,5]),discarded=stats(a0[:,8]-a0[:,9]),reweight=stats(a0[:,15]-a0[:,13]),old_basis=stats(a0[:,4]+a0[:,8]-a0[:,5]-a0[:,9]),AP=stats(a0[:,10]))
  np.testing.assert_allclose(sum(q[n][l]['mean'] for l in ('matched','discarded','reweight')),q[n]['old_basis']['mean']+q[n]['reweight']['mean'],atol=1.e-9)
 for l,m in [('with',sel),('without',~sel&u),('empty',~u)]:q[l]=dict(count=int(m.sum()),front_ap=stats(a[:,0,10]*m*100),old_basis=stats((a[:,0,4]-a[:,0,5]+100*(a[:,0,8]-a[:,0,9]))*m),net_ap=stats(a[:,:,10].sum(1)*m*100))
 print(k,[(r,round(q[r]['AP']['mean'],4),q[r]['eligible'],q[r]['positives']) for r in ['front','middle','late']],[(r,round(q[r]['front_ap']['mean'],4)) for r in ['with','without']])
write('coverage_posthoc.json',out)
print('other',list(read(D/'paired.json')['SR-P01']['transitions'].items()));print((D/'plan.md').read_text('utf-8-sig')[:560]);
