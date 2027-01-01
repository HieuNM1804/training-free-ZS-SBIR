"""Represent paired contours from the existing gallery, without any sketch data."""
from without_fp31 import Readouts,load,paths,data,t,np,hashlib,Path,log
from selcore import init,save
from cr_propose import file_hash
from PIL import Image
import cv2


def rgb(image):
    return t.from_numpy(np.array(image,dtype=np.uint8))


@t.inference_mode()
def run(model,j):
    _,files,_,_,_=paths('sketchy_'+j)
    source=data.Images(files,rgb,view='contours')
    h=hashlib.sha256()
    out=[]
    for i,views in enumerate(data.threaded_batches(source,192,10,True)):
        h.update(memoryview(views.numpy()).cast('B'))
        # Each image has the two fixed contour views in tf_sbir.data.
        code=model.photos(views.cuda(non_blocking=True).flatten(0,1))
        out.append(code.view(len(views),2,2,512).cpu())
        if i%20==0:log(j,i*192,len(files))
    all_=t.cat(out)
    assert all_.shape==(len(files),2,2,512)
    assert (all_.norm(dim=-1)-1).abs().max()<5e-6
    path=Path('shape'+j+'.npy')
    assert not path.exists()
    np.save(path,all_.numpy())
    save('shape_bank',j,dict(device=t.cuda.get_device_name(),views=data.CONTOURS,cv=cv2.__version__,
             workers=10,rows=len(files),pixels=h.hexdigest(),sha=file_hash(path),readers=['native','fp']))


if __name__=='__main__':
    init()
    with t.inference_mode():
        m=Readouts(load())
        for j in '12':run(m,j)
    print('DONE')
