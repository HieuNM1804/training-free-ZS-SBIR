"""Prepare a fixed public text artifact; no benchmark or model access."""
from pathlib import Path
import hashlib,heapq,json,urllib.request
import pyarrow.parquet as pq
OUT=Path('.cache/caption-context-corpus')
FILES=[('train-00000-of-00002.parquet','d6c39ef1013b2b87292c4e36d99f1a2c8b3f9505eb5e415d4c12a6921ded818c'),('train-00001-of-00002.parquet','beb0e44e069b5e2c59ee1f3f3b50d7a19df10fd8bd1f88354c0167caa81a8ab2')]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True);heap=[];members=set();rows=0;sources=[]
    for filename,digest in FILES:
        path=OUT/filename
        url='https://huggingface.co/datasets/google-research-datasets/conceptual_captions/resolve/main/unlabeled/'+filename+'?download=true'
        if not path.exists():
            req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(req,timeout=45) as r,path.with_suffix('.partial').open('wb') as f:
                for block in iter(lambda:r.read(1048576),b''):f.write(block)
            path.with_suffix('.partial').replace(path)
        assert sha(path)==digest
        source=pq.ParquetFile(path);assert 'caption' in source.schema.names
        for batch in source.iter_batches(columns=['caption'],batch_size=65536):
            for caption in batch.column(0).to_pylist():
                rows+=1
                if not caption or caption in members:continue
                score=int.from_bytes(hashlib.sha256(caption.encode('utf-8')).digest(),'big')
                value=(-score,caption)
                if len(heap)<100000:heapq.heappush(heap,value);members.add(caption)
                elif score<-heap[0][0]:
                    removed=heapq.heapreplace(heap,value);members.remove(removed[1]);members.add(caption)
        sources.append(dict(url=url,sha256=digest,rows=source.metadata.num_rows))
        print('CORPUS_SOURCE',filename,rows,len(heap),flush=True)
    captions=[v for _,v in sorted(heap,reverse=True)]
    assert len(captions)==len(set(captions))==100000
    target=OUT/'captions.json';target.write_bytes((json.dumps(captions,ensure_ascii=False)+'\n').encode('utf-8'))
    report=dict(sources=sources,rows=rows,selected=100000,selection='smallest SHA256 of unique exact caption text',captions_sha256=sha(target),images_downloaded=False,benchmark_access=False,model_used=False)
    (OUT/'corpus.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
    print('CORPUS_READY',json.dumps(report),flush=True)


if __name__=='__main__':main()
