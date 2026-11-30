"""Forward-only identity checks for the exact shared-patch reader."""
import torch
from torch.nn.functional import normalize

@torch.inference_mode()
def check_reader(reader,tokens,blank):
    donors=reader.donors(tokens[:,0])[:,:3];B,C,D=donors.shape
    mixed=tokens[:,None].expand(-1,C,-1,-1).clone();mixed[:,:,0]=donors
    output=reader.b(mixed.reshape(B*C,-1,D).permute(1,0,2))[0]
    full=normalize(reader.v.ln_post(output)@reader.v.proj,dim=-1).reshape(B,C,-1)
    shared=reader.read(tokens,donors);error=float((full-shared).abs().max())
    assert error<1e-5,error
    native=reader.read(tokens,tokens[:,:1])[:,0]
    full_native=reader.b(tokens.permute(1,0,2))[0]
    full_native=normalize(reader.v.ln_post(full_native)@reader.v.proj,dim=-1)
    native_error=float((native-full_native).abs().max());assert native_error<1e-5
    order=[2,0,1];permuted=reader.read(tokens[order],donors[order])
    permutation_error=float((shared[order]-permuted).abs().max())
    single=reader.read(tokens[1:2],donors[1:2])
    single_error=float((single-shared[1:2]).abs().max())
    assert max(permutation_error,single_error)<1e-5
    zero=reader.evidence(blank,blank)[0];assert zero.abs().max()==0
    lifted=normalize(reader.v.ln_post(reader.donors(tokens[:1,0])[0])@reader.v.proj,dim=-1)
    sim=lifted@reader.bank.T;diag=sim.diag()
    return dict(full_block_max_error=error,native_reader_max_error=native_error,permutation_error=permutation_error,singleton_error=single_error,null_identity_max_error=0.,lifted_mean_cosine=float(diag.mean()),lifted_min_cosine=float(diag.min()),lifted_word_top1=float((sim.argmax(1)==torch.arange(len(diag),device=sim.device)).float().mean()))
