"""Convert original frozen CLIP sketch features into fixed baseline queries."""
from pathlib import Path
import argparse,hashlib,json,torch
from query import Baseline
HERE=Path(__file__).resolve().parent

def load_model(device):
    metadata=json.loads((HERE/'construction.json').read_text())
    path=HERE/'constants.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==metadata['constants_sha256']
    constants=torch.load(path,map_location=device,weights_only=True)
    assert constants['atoms'].shape==(601,512)
    return Baseline(constants)

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sketch-features',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    features=torch.load(args.sketch_features,map_location=args.device,weights_only=True)
    assert isinstance(features,torch.Tensor) and features.ndim==2 and features.shape[1]==512
    assert features.shape[0]>0 and torch.isfinite(features).all()
    queries=load_model(args.device)(features)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(queries.cpu(),args.output)
    print(json.dumps(dict(queries=len(queries),dimensions=512,k=8,beta=None,softmax=False,
        aggregation='unweighted_sum',divide_by_k=False,output=str(args.output))))

if __name__=='__main__':main()
