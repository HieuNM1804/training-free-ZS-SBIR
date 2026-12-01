"""Fresh-process inference check with no construction modules imported."""
import sys,json,torch
from lean_index import LeanPublicIndex

if __name__=='__main__':
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode():
        index=LeanPublicIndex.load(sys.argv[1])
        fixture=torch.load(sys.argv[2],weights_only=True,map_location='cuda')
        scores=index.score(fixture['query'])
        expected=fixture['scores']
        assert torch.equal(scores,expected)
        forbidden=['nltk','best_index','native_clip','text_encoder','build_public_method']
        assert not any(name in sys.modules for name in forbidden)
        print(json.dumps({'fresh_process_score_error':float((scores-expected).abs().max()),
                          'queries':len(scores),'construction_modules_loaded':False,
                          'gradient_enabled':torch.is_grad_enabled()}))
