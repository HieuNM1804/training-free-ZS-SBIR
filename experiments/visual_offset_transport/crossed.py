"""Post hoc. Match the image-only and text-mediated photo readout changes."""
from report import load,Bootstrap,write
import numpy as np

def audit():
    m,z=load();bs=Bootstrap(z['class_ids']);h=z['path_data'].astype(float)
    assert [m['modes'][i] for i in (1,5,17,18,19)]==['FP','RFP','Best201','Best202','VisualCross']
    arrays={k:z[k].astype(float)*(1 if k=='hits200' else 100) for k in ('ap_all','ap200','hits200',*m['fields'][-4:])}
    arrays.update(deep=100*h[:,3,:,1],margin=h[:,5,:,0],source=100*h[:,7,:,2])
    result={}
    for key,x in arrays.items():
        visual=x[:,19]-x[:,1];semantic=x[:,18]-x[:,5];effect=semantic-visual
        np.testing.assert_allclose(effect,(x[:,18]-x[:,19])-(x[:,5]-x[:,1]),atol=1.e-10,rtol=0)
        result[key]={k:bs.ci(bs.total(a)) for k,a in dict(visual=visual,semantic=semantic,
          mediation=effect,letter_FP=x[:,5]-x[:,1],letter_cross=x[:,18]-x[:,19],
          best_delta=x[:,18]-x[:,17]).items()}
    write('effects.json',result)
    return result
if __name__=='__main__':audit()
