"""Observe native affine query origins; intervene only on the final CLS readout."""
import math
import torch
from torch.nn.functional import linear, normalize


class AffineReader:
    names = ('native', 'remove_bare_bias', 'remove_effective_origin',
             'remove_effective_origin_rms', 'origin_only')
    axes = ('origin_query_norm_ratio', 'bare_query_norm_ratio',
            'origin_logit_rms_ratio', 'bare_logit_rms_ratio', 'content_logit_rms_ratio',
            'content_origin_logit_cosine', 'native_content_tv', 'native_matched_tv',
            'native_self', 'native_white', 'content_self', 'content_white',
            'matched_self', 'matched_white', 'origin_self', 'origin_white',
            'native_entropy', 'content_entropy', 'matched_entropy',
            'rms_multiplier', 'zero_content_fallback')

    def __init__(self, model):
        self.model = model
        self.visual = model.visual
        self.handles = [b.register_forward_pre_hook(self.capture)
                        for b in self.visual.transformer.resblocks]
        self.mean = self.visual.proj.new_tensor([.48145466, .4578275, .40821073])[None, :, None, None]
        self.std = self.visual.proj.new_tensor([.26862954, .26130258, .27577711])[None, :, None, None]

    @staticmethod
    def centered(z):
        return z - z.mean(-1, keepdim=True)

    @staticmethod
    def rms(z):
        return z.square().mean(-1, keepdim=True).sqrt()

    def capture(self, block, args):
        incoming = args[0]
        y = block.ln_1(incoming)
        length, batch, width = y.shape
        a = block.attn
        heads, dim = a.num_heads, width // a.num_heads
        def reshape(z):
            return z.permute(1, 0, 2).reshape(batch, length, heads, dim).permute(0, 2, 1, 3)
        q, k, v = map(reshape, linear(y, a.in_proj_weight, a.in_proj_bias).chunk(3, -1))
        q = q[:, :, :1]
        q0flat = linear(block.ln_1.bias, a.in_proj_weight[:width], a.in_proj_bias[:width])
        q0 = q0flat.reshape(1, heads, 1, dim)
        bq = a.in_proj_bias[:width].reshape(1, heads, 1, dim)
        native = (q @ k.transpose(-1, -2) / math.sqrt(dim)).squeeze(2)
        origin = (q0 @ k.transpose(-1, -2) / math.sqrt(dim)).squeeze(2)
        bare = (bq @ k.transpose(-1, -2) / math.sqrt(dim)).squeeze(2)
        content = native - origin
        nc, oc, bc, cc = map(self.centered, (native, origin, bare, content))
        nr, cr = self.rms(nc), self.rms(cc)
        fallback = cr == 0
        multiplier = nr / torch.where(fallback, torch.ones_like(cr), cr)
        matched = torch.where(fallback, native, cc * multiplier)
        conditions = dict(native=native, remove_bare_bias=native-bare,
                          remove_effective_origin=content,
                          remove_effective_origin_rms=matched, origin_only=origin)
        probs = {name: z.softmax(-1) for name, z in conditions.items()}
        pn, pc, pm, po = [probs[name] for name in
                         ['native', 'remove_effective_origin', 'remove_effective_origin_rms', 'origin_only']]
        def norm_ratio(z):
            return (z.norm(dim=-1) / q.norm(dim=-1).clamp_min(1e-12)).squeeze(-1)
        values = [norm_ratio(q0), norm_ratio(bq),
                  (self.rms(oc)/nr.clamp_min(1e-12)).squeeze(-1),
                  (self.rms(bc)/nr.clamp_min(1e-12)).squeeze(-1),
                  (cr/nr.clamp_min(1e-12)).squeeze(-1),
                  (normalize(cc, dim=-1)*normalize(oc, dim=-1)).sum(-1),
                  .5*(pn-pc).abs().sum(-1), .5*(pn-pm).abs().sum(-1)]
        for p in [pn, pc, pm, po]:
            values.extend([p[:, :, 0], (p[:, :, 1:]*self.white[:, None]).sum(-1)])
        values.extend([-(p*p.clamp_min(1e-30).log()).sum(-1) for p in [pn, pc, pm]])
        values.extend([multiplier.squeeze(-1), fallback.squeeze(-1).float()])
        self.stats.append(torch.stack(values, -1))
        if block is self.visual.transformer.resblocks[-1]:
            self.last = (incoming, y, q, k, v, q0, probs)
            self.last_checks = dict(rms_match_relative=float(
                ((self.rms(self.centered(matched))-nr).abs()/nr.clamp_min(1e-12)).max()))

    def finish(self, hidden):
        return normalize((self.visual.ln_post(hidden) @ self.visual.proj).float(), dim=-1)

    def extract(self, pixels):
        raw = (pixels*self.std+self.mean)*255
        byte = raw.round()
        assert float((raw-byte).abs().max()) < 2e-4
        self.white = (byte.unfold(2,32,32).unfold(3,32,32) == 255).all(dim=(1,4,5)).flatten(1)
        self.stats = []
        native = normalize(self.model.encode_image(pixels).float(), dim=-1)
        assert len(self.stats) == 12
        incoming, y, q, k, v, q0, probs = self.last
        block = self.visual.transformer.resblocks[-1]
        batch, heads, length, dim = v.shape
        outputs = {}
        for name, p in probs.items():
            value = (p.unsqueeze(-2) @ v).squeeze(-2).reshape(batch, heads*dim)
            h = incoming[0] + linear(value, block.attn.out_proj.weight, block.attn.out_proj.bias)
            h = h + block.mlp(block.ln_2(h))
            outputs[name] = self.finish(h)
        errors = dict(self.last_checks, native_final_replay=float((outputs['native']-native).abs().max()))
        assert errors['native_final_replay'] < 3e-6 and errors['rms_match_relative'] < 2e-6, errors
        outputs['native'] = native
        return outputs, torch.stack(self.stats, 1), self.white, errors

    def algebra_checks(self):
        """Independent float64 identities on actual states, without changing weights."""
        incoming, y, q, k, v, q0, probs = self.last
        block = self.visual.transformer.resblocks[-1]
        a = block.attn
        width = incoming.shape[-1]
        beta = block.ln_1.bias.double()
        weight, bias = a.in_proj_weight.double(), a.in_proj_bias.double()
        state = y[:, :1].double()
        origin = linear(beta, weight, bias)
        full = linear(state, weight, bias)
        direct = linear(state-beta, weight, None) + origin
        delta = torch.arange(width, dtype=torch.float64, device=state.device).sin()
        shifted_beta = beta + delta
        shifted_bias = bias - linear(delta, weight, None)
        shifted = linear(state+delta, weight, shifted_bias)
        shifted_origin = linear(shifted_beta, weight, shifted_bias)
        heads, dim = a.num_heads, width//a.num_heads
        def shape(z):
            return z[:, 0].reshape(len(z), heads, dim).permute(1,0,2)
        qq, kk, vv = map(shape, full.chunk(3,-1))
        logits = qq[:, :1] @ kk.transpose(-1,-2) / math.sqrt(dim)
        key_origin = origin[width:2*width].reshape(heads,1,dim)
        removed = qq[:, :1] @ (kk-key_origin).transpose(-1,-2) / math.sqrt(dim)
        native_rms = self.rms(self.centered(logits))
        q_origin = origin[:width].reshape(heads,1,dim)
        content_logits = (qq[:, :1]-q_origin) @ kk.transpose(-1,-2) / math.sqrt(dim)
        origin_logits = q_origin @ kk.transpose(-1,-2) / math.sqrt(dim)
        errors = dict(affine_decomposition=float((full-direct).abs().max()),
                      shifted_qkv_identity=float((full-shifted).abs().max()),
                      effective_origin_shift_identity=float((origin-shifted_origin).abs().max()),
                      key_origin_softmax_identity=float((logits.softmax(-1)-removed.softmax(-1)).abs().max()),
                      logit_decomposition=float((logits-content_logits-origin_logits).abs().max()))
        assert max(errors.values()) < 1e-10, errors
        errors['bare_bias_shift_norm'] = float((bias[:width]-shifted_bias[:width]).norm())
        return errors

    @torch.inference_mode()
    def __call__(self, pixels, verify=False):
        output, stats, white, errors = self.extract(pixels)
        if verify:
            fixture = self.algebra_checks()
            reverse, _, _, _ = self.extract(pixels.flip(0))
            singleton, _, _, _ = self.extract(pixels[:1])
            errors['feature_order'] = max(float((v-reverse[k].flip(0)).abs().max()) for k,v in output.items())
            errors['feature_singleton'] = max(float((v[:1]-singleton[k]).abs().max()) for k,v in output.items())
            assert errors['feature_order'] < 3e-6 and errors['feature_singleton'] < 3e-6, errors
        else:
            fixture = None
        return output, stats, white, errors, fixture

    def close(self):
        for handle in self.handles:
            handle.remove()
