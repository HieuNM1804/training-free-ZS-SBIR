"""Separate calibration vocabulary from retrieval candidate vocabulary."""
from pathlib import Path
import hashlib,json,sys,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'vocabulary-geometry-v1'
B=P/'baseline-k8-sum-branch/package'
from text_encoder import FrozenTextEncoder
from geometry import FrozenTextGeometry

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    word_path=Path(__file__).parent/'words20k.json'
    assert hashlib.sha256(word_path.read_bytes()).hexdigest()=='9f9e92d2baf7a3d3f239b81f3718994c8a4d7c24d0a4552cd940d8b30c573ae9'
    words=json.loads(word_path.read_text());base=json.loads((B/'words.json').read_text())
    assert len(words)==len(set(words))==20000 and words[:601]==base
    encoder=FrozenTextEncoder()
    source=encoder.encode(['a sketch of a '+w+'.' for w in words]).double()
    target=encoder.encode(['a photo of a '+w+'.' for w in words]).double()
    print('TEXT_ENCODED',len(words),flush=True)
    outputs={}
    for calibration in [601,20000]:
        g=FrozenTextGeometry(source[:calibration],target[:calibration])
        _,_,vh=torch.linalg.svd(target[:calibration],full_matrices=False);axes=vh[:2].T
        s=normalize(source-(source@g.domain)@g.domain.T,dim=-1)
        s=normalize(s-(s@g.common)@g.common.T,dim=-1)
        atoms=normalize((s@g.source_basis)*g.source_scale,dim=-1)
        targets=normalize(target-(target@axes)@axes.T,dim=-1)
        left,_,right=torch.linalg.svd(g.source.T@g.target,full_matrices=False)
        for vocabulary in [601,20000]:
            constants=dict(domain=g.domain,common=g.common,input_basis=g.source_basis,
                input_scale=g.source_scale,atoms=atoms[:vocabulary],target=targets[:vocabulary],
                output_basis=g.target_basis,output_scale=g.target_scale,
                rotation_left=left[:,:128],rotation_right=right[:128])
            path=O/f'g{calibration}-v{vocabulary}.pt'
            torch.save({k:v.cpu() for k,v in constants.items()},path)
            outputs[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
            print('CONSTANTS',path.name,flush=True)
    encoder.verify();assert encoder.truncated==0
    (O/'constants-manifest.json').write_text(json.dumps(outputs,indent=2))
if __name__=='__main__':main()
