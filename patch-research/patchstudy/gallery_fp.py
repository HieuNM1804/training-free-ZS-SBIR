from without_fp31 import *
@t.inference_mode()
def main():
    m=Readouts(load());log(t.cuda.get_device_name())
    for j in '12':
        split='sketchy_'+j;_,g,gl,q,y=paths(split)
        photo=encode_gallery(m,g,split)[1].contiguous().cpu().numpy()
        assert np.isfinite(photo).all() and abs(np.linalg.norm(photo,axis=0)-1).max()<1e-4
        file=Path('photo'+j+'.npy');np.save(file,photo);log(file,photo.shape,hashlib.sha256(file.read_bytes()).hexdigest())
    log('DONE')
main()
