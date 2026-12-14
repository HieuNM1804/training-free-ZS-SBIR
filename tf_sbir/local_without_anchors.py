"""Static visual read and local lexical agreement with the unchanged B1, without any photo bank."""

from pathlib import Path
from threading import Lock

import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import routes
from experiments.query_cue_dependence.study import historical
from tf_sbir.data import normal_transform
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.local_agreement_retrieval import local_agreement
from tf_sbir.patch_logit_evidence import decompose
from tf_sbir.single_noun import NounMatch
from tf_sbir.static_patch_read import filters,read
from tf_sbir.text_visual_fusion import TextQuery,VisualReadouts,check_file


class LocalWithoutAnchors:
    """Only the pretrained model, constants.pt and raw-text-bank.pt are used."""

    @torch.inference_mode()
    def __init__(self, checkpoint, assets=None):
        folder = Path(assets) if assets else Path(__file__).resolve().parents[1]/"baselines/text601_k8_sum"
        self.b1 = TextQuery(folder/"constants.pt")
        self.query = historical()
        raw = folder/"raw-text-bank.pt"
        check_file(raw,"c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e")
        words = torch.load(raw,weights_only=True,map_location="cuda")
        self.draw = F.normalize(words["source"].float())
        self.photo = F.normalize(words["target"].float())
        self.reader = VisualReadouts(checkpoint)
        self.fiber = Fiber(self.reader)
        self.filters = filters(self.reader)
        self.transform = normal_transform()
        self._lock = Lock()

    def _features(self,pixels):
        ends,spatial = [],[]
        def capture(module,inputs,output):
            spatial.append(read(self.reader,output[1:],self.filters))
        with self._lock:
            first = self.reader.blocks[-2].register_forward_hook(capture)
            last = self.reader.blocks[-1].ln_2.register_forward_pre_hook(lambda m,x:ends.append(x[0]))
            try:
                _,u,delta,values,error = decompose(self.reader,pixels)
            finally:
                first.remove()
                last.remove()
        if len(ends)!=2 or len(spatial)!=1 or error>=6e-5:
            raise RuntimeError("Incomplete CLIP decomposition")
        reflected,_ = routes.candidate(self.fiber,ends[0],ends[1]-ends[0],"exchange")
        return u,reflected,delta,values,spatial[0]

    @torch.inference_mode()
    def encode(self,images,role,controls=False):
        if role not in ("sketch","photo"):
            raise ValueError("Expected sketch or photo")
        x = images if isinstance(images,torch.Tensor) else torch.stack([
            self.transform(im.convert("RGB")) for im in images])
        if not x.is_floating_point() or x.ndim!=4 or x.shape[1:]!=(3,224,224) or not len(x):
            raise ValueError("Expected normalized CLIP pixels")
        u,v,delta,values,visual = self._features(x.cuda().float())
        point = self.query(self.b1,u,601,30) if role=="sketch" else u
        result = dict(point=point,visual=visual)
        if role=="photo":
            # Reproduce the original photo path, including its numerical order of operations.
            raw = (100*(u @ self.photo.T)).softmax(1)
            shift = 100*((v-u) @ self.photo.T)
            result["lexical"] = (raw.clamp_min(1e-35).log()+shift).softmax(1)
            if controls:
                result["native"] = raw
            return result
        weights = delta.norm(dim=2)
        total = weights.sum(1,keepdim=True).clamp_min(1e-20)
        mass = weights/total
        # Only the B1 constants enter the prior. NounMatch.prior is a pure function of self.b1.
        prior = NounMatch.prior(self,v,601,10).float()
        result["lexical"] = local_agreement(u,v,prior,mass,total,values,self.draw)
        if controls:
            result["native"] = (100*(u @ self.draw.T)).softmax(1)
            original = NounMatch.prior(self,u,601,10).float()
            for i,z,p in ((0,u,original),(1,v,prior)):
                global_words = (100*(z @ self.draw.T)).softmax(1)
                ones = torch.ones_like(prior)
                result[f"{i}00"] = global_words
                result[f"{i}01"] = F.normalize((global_words*p).sqrt(),p=1)
                root = local_agreement(u,z,ones,mass,total,values,self.draw)
                result[f"{i}10"] = F.normalize(root.square(),p=1)
                result[f"{i}11"] = local_agreement(u,z,p,mass,total,values,self.draw)
        return result

    @staticmethod
    def scores(q,g):
        return (q["lexical"] @ g["lexical"].T)*((q["point"] @ g["point"].T+q["visual"] @ g["visual"].T)/2)
