from pathlib import Path
import numpy as np,torch as t,sys
t.set_num_threads(1);t.set_grad_enabled(False)
p=Path('/kaggle/working/wrong308a')/sys.argv[1]/'posterior_q.bin'
x=t.from_numpy(np.fromfile(p,'<f4').reshape(-1,32875));v,j=x.topk(512)
assert len(v)==[14179,12694][int(sys.argv[1])] and v[:,0].min()>0
np.savez_compressed('p424.npz',prob=v[:,0].numpy(),h=j[:,0].numpy());print('done',len(v))
