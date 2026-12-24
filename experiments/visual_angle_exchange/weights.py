from report import *
meta,z=load();b=Bootstrap(z['class_ids']);x=100*z['path_data'][:,3:];stats=lambda v:b.ci(b.total(v));o={}
for k in read(D/'decision.json')['comparisons']:
 i,j=map(MODES.index,k.split('-'));r=o[k]={};w=x[:,:,i]-x[:,:,j];reweight=w[:,:,10]-(w[:,:,4]+w[:,:,8]-w[:,:,13]);fresh=w[:,:,15]-w[:,:,13]
 np.testing.assert_allclose(reweight.sum(1),100*(z['path_data'][:,0,i,11]-z['path_data'][:,0,j,11]),atol=1e-8)
 np.testing.assert_allclose((w[:,:,4]-w[:,:,5]+w[:,:,8]-w[:,:,9]+fresh+reweight).sum(1),100*(z['ap_all'][:,i].astype(float)-z['ap_all'][:,j]),atol=.0001)
 for h,name in enumerate(['front','middle','late']):r[name]=dict(shared_reweight=stats(reweight[:,h]),new_error_reweight=stats(fresh[:,h]),reconstructed=stats(w[:,h,4]-w[:,h,5]+w[:,h,8]-w[:,h,9]+fresh[:,h]+reweight[:,h]))
write('weight_check.json',o);print('identity OK',len(o),len(x),o['P01-SR']['late']);print('gpu',__import__('pull').status()['gpu']);print((D.parent/'P112/README.md').read_text('utf-8-sig')[:1230]);print((D.parent/'P111/README.md').read_text('utf-8-sig')[:1080]);
