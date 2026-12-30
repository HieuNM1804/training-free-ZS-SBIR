from pairmetrics import *
@t.inference_mode()
def compare(split):
    while not Path('views.done').exists():time.sleep(3)
    m,l,p,src=metadata(); q=readfeat('q_fp');g=readfeat('p_fp');hn,hp=pairs(predict(q,g),l,p,src);store={};gaps={}
    for key in ['gray','soft','border_sim','complement','periphery','rotate']:
        alt=readfeat('p_'+key)
        gaps[key]=summarize(key,split,q,alt,l,p,src,hn,hp,store)
        gaps[key+'_avg']=summarize(key+'_avg',split,q,F.normalize(g+alt),l,p,src,hn,hp,store)
    np.savez('scores1.npz',**store);Path('gaps1.json').write_text(json.dumps(gaps));log('done')
if __name__=='__main__':compare(sys.argv[1])
