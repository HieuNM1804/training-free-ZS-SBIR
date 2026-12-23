from experiments.one_sketch.evaluate import ext1_paths, data, pixels
from experiments.one_sketch.worker import variants
import torch,cv2,numpy as np,json
names=sorted(data.UNSEEN_CLASSES['sketchy_1'])
_,qs=ext1_paths(names,False)
def measure(rgb):
 g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
 return int((255-g).sum()),cv2.connectedComponents((g<=127).astype('uint8'),connectivity=8)[0]-1
rows=[]
for q in qs:
 x=pixels(q)
 rows.append([measure(x)]+[measure(v[0].numpy()) for v in variants(torch.from_numpy(x)[None])]);del x
print(json.dumps(rows,separators=(',',':')))

