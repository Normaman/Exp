"""V2 independent background/residual reconstruction, NOT an official reproduction.

Independent implementation of the published/official CRM operation order:
low-prior fusion -> sequential candidate mutual revision -> low-prior update.
Reference: https://github.com/kuijiang94/FMRNet/blob/main/FMRNet.py
There is no original FFT/front CA/FreRefine/tail CA in this replacement.
"""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.local_band_transfer_v2.operators import haar_analysis, haar_synthesis

ARMS = ("self", "mutual")
AUDITS = ("native", "self_attention", "no_feedback", "no_prior", "shuffle_prior", "off")


class ChannelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def separable(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels),
                         nn.Conv2d(in_channels, out_channels, 1))


class ChannelGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        inner = max(1, width//4)
        self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, inner, 1, bias=False),
            nn.ReLU(), nn.Conv2d(inner, width, 1, bias=False), nn.Sigmoid())

    def forward(self, x):
        return x*self.net(x)


class Fusion(nn.Module):
    """FFB/S2FB-style ordered fusion; residual belongs to the FIRST argument."""
    def __init__(self, width):
        super().__init__()
        self.project = separable(2*width, width)
        self.gate = ChannelGate(width)

    def forward(self, first, second):
        return first + self.gate(self.project(torch.cat((first, second), 1)))


class RevisionConv(nn.Module):
    """RCAB-D-style two separable convolutions followed by ordered fusion."""
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(separable(width, width), nn.GELU(), separable(width, width))
        self.gate = ChannelGate(width)
        self.fuse = Fusion(width)

    def forward(self, x):
        return self.fuse(self.gate(self.body(x)), x)


class GatedFFN(nn.Module):
    def __init__(self, width):
        super().__init__()
        inner = int(width*2.66)
        self.input = nn.Conv2d(width, 2*inner, 1, bias=False)
        self.local = nn.Conv2d(2*inner, 2*inner, 3, padding=1, groups=2*inner, bias=False)
        self.output = nn.Conv2d(inner, width, 1, bias=False)
        self.activation = nn.PReLU()

    def forward(self, x):
        a, b = self.local(self.input(x)).chunk(2, 1)
        return self.output(self.activation(a)*b)


class CandidateAttention(nn.Module):
    """First candidate supplies Q; second supplies K/V (CHANNEL attention).

    Explicit FP32 scores avoid half-precision normalization/softmax overflow.
    Matches FMRNet STEM_att's less-obvious convention: the first argument is
    the query/residual, but CRM adds the returned revision to the SECOND
    candidate. Thus an R query revises B using B values, not injected R values.
    Attention operates at half the candidate width as in official STEM_att.
"""
    def __init__(self, width, heads=4):
        super().__init__()
        inner = width//2
        if inner % heads:
            raise ValueError("Half width must be divisible by attention heads")
        self.heads = heads
        self.query_input = nn.Conv2d(width, inner, 1, bias=False)
        self.reference_input = nn.Conv2d(width, inner, 1, bias=False)
        self.qnorm, self.knorm, self.vnorm = (ChannelNorm(inner) for _ in range(3))
        self.q = nn.Conv2d(inner, inner, 3, padding=1, groups=inner, bias=False)
        self.k = nn.Conv2d(inner, inner, 3, padding=1, groups=inner, bias=False)
        self.v = nn.Conv2d(inner, inner, 3, padding=1, groups=inner, bias=False)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.attention_output = nn.Conv2d(inner, inner, 1, bias=False)
        self.ffn_norm, self.ffn = ChannelNorm(inner), GatedFFN(inner)
        self.output = nn.Conv2d(inner, width, 1, bias=False)

    def forward(self, query, reference):
        reference, query = self.reference_input(reference), self.query_input(query)
        b, c, h, w = query.shape
        pack = lambda value: value.reshape(b, self.heads, c//self.heads, h*w)
        q, k, v = pack(self.q(self.qnorm(query))), pack(self.k(self.knorm(reference))), pack(self.v(self.vnorm(reference)))
        with torch.autocast(device_type=query.device.type, enabled=False):
            scores = F.normalize(q.float(), dim=-1) @ F.normalize(k.float(), dim=-1).transpose(-1, -2)
            weights = (scores*self.temperature.float()).softmax(-1)
            message = (weights @ v.float()).reshape(b, c, h, w)
        updated = query + self.attention_output(message.to(query.dtype))
        return self.output(updated + self.ffn(self.ffn_norm(updated)))


class MutualRevision(nn.Module):
    """Sequential CRM: prior -> candidates -> B then R -> next prior.

Here B/R are unconstrained latent candidates, NOT identified clean/rain maps.
The self control removes only DIRECT mutual attention, not all common-prior coupling.
"""
    def __init__(self, width):
        super().__init__()
        self.prior_to_r, self.prior_to_b = Fusion(width), Fusion(width)
        self.r_first, self.b_first = RevisionConv(width), RevisionConv(width)
        self.r_to_b, self.b_to_r = CandidateAttention(width), CandidateAttention(width)
        self.b_second, self.r_second = RevisionConv(width), RevisionConv(width)
        self.feedback = nn.Sequential(nn.Conv2d(2*width, width//2, 3, padding=1, bias=False),
            RevisionConv(width//2), nn.Conv2d(width//2, width, 3, padding=1, bias=False))

    def forward(self, a, r, b, mutual=True, feedback=True, prior=True):
        condition = a if prior else a*0
        r1 = r + self.r_first(self.prior_to_r(condition, r))
        b1 = b + self.b_first(self.prior_to_b(condition, b))
        b2 = b1 + self.b_second(self.r_to_b(r1 if mutual else b1, b1))
        r2 = r1 + self.r_second(self.b_to_r(b2 if mutual else r1, r1))
        change = self.feedback(torch.cat((r2, a), 1))
        # Compute even in no-feedback control: identical parameter capacity and
        # graph coverage, but this edge has EXACTLY zero forward/backward effect.
        a2 = a + change*(1 if feedback else 0)
        return a2, r2, b2


class SplitReconstruction(nn.Module):
    """Separated writes: background alone updates the restoration path.

    RGB supervision reads the EXACT background payload being written, not a
    parallel restoration network. Residual readout is independent and signed.
    R reaches the background via CRM and A0-A; no direct R->background concat.
    """
    def __init__(self, channels, arm="mutual", depth=3):
        super().__init__()
        if arm not in ARMS or depth < 1:
            raise ValueError("Invalid V2 arm/depth")
        self.channels,self.arm,self.depth = channels,arm,depth
        self.inner = max(16,min(96,channels//2)//8*8)
        d = self.inner
        self.stem = nn.Sequential(nn.Conv2d(4*channels,d,3,padding=1,bias=False),
            ChannelNorm(d),nn.GELU(),RevisionConv(d))
        self.prior = nn.Sequential(nn.Conv2d(channels+3,d,3,padding=1,bias=False),ChannelNorm(d))
        self.r_stem,self.b_stem = nn.Conv2d(d,d,3,padding=1),nn.Conv2d(d,d,3,padding=1)
        self.revisions = nn.ModuleList(MutualRevision(d) for _ in range(depth))
        self.background_norm,self.residual_norm = ChannelNorm(2*d),ChannelNorm(2*d)
        self.background_readout = nn.Conv2d(2*d,4*channels,1,bias=False)
        self.residual_readout = nn.Conv2d(2*d,4*channels,1,bias=False)
        self.background_rgb = nn.Conv2d(channels,3,1,bias=False)
        self.residual_rgb = nn.Conv2d(channels,3,1,bias=False)
        # RGB readouts are NONZERO, avoiding two serial zero projections.
        # Main and auxiliary B/D feature readouts open at the first update.
        nn.init.zeros_(self.background_readout.weight)
        nn.init.zeros_(self.residual_readout.weight)
        self.audit,self.latest_stats = "native",{}

    def reconstruct(self,a0,a,r,b,size,prior=True):
        complement = a0-a if prior else a*0
        prior_residual = a if prior else a*0
        coefficients = self.background_readout(self.background_norm(torch.cat((b,complement),1)))
        background = haar_synthesis(tuple(coefficients.float().chunk(4,1)),size)
        return background,(r,prior_residual)

    def forward(self,image,current,writeback_scale=None,return_aux=False):
        if self.audit not in AUDITS:
            raise ValueError(self.audit)
        if image is None or image.ndim != 4 or image.shape[1] != 3 or image.shape[0] != current.shape[0]:
            raise ValueError("Paired degraded RGB observation required")
        bands,size = haar_analysis(current.float())
        observation = F.interpolate(image.float(),size=current.shape[-2:],mode="bilinear",align_corners=False)
        observed_bands,_ = haar_analysis(observation)
        stem = self.stem(torch.cat(bands,1))
        a0 = self.prior(torch.cat((bands[0],observed_bands[0]),1))
        if self.audit == "shuffle_prior":
            a0 = a0.roll((max(1,a0.shape[-2]//2),max(1,a0.shape[-1]//3)),(-2,-1))
        a,r,b = a0,self.r_stem(stem),self.b_stem(stem)
        changes = []
        mutual = self.arm == "mutual" and self.audit != "self_attention"
        prior = self.audit != "no_prior"
        for block in self.revisions:
            previous = a
            a,r,b = block(a,r,b,mutual,self.audit != "no_feedback",prior)
            changes.append((a-previous).detach().float().square().mean().sqrt())
        payload,residual_inputs = self.reconstruct(a0,a,r,b,size,prior)
        if self.audit == "off":
            payload = payload*0
        payload = payload.to(current.dtype)
        with torch.no_grad():
            rms = lambda x: x.detach().float().square().mean().sqrt()
            self.latest_stats = dict(prior_initial_rms=rms(a0),prior_final_rms=rms(a),
                prior_revision_rms=torch.stack(changes).mean(),low_complement_rms=rms(a0-a),
                candidate_b_rms=rms(b),candidate_r_rms=rms(r),candidate_difference_rms=rms(b-r),
                payload_rms=rms(payload))
            if writeback_scale is not None:
                self.latest_stats["effective_update_rms"] = rms(writeback_scale*payload)
        if not return_aux:
            return payload
        residual_coefficients = self.residual_readout(self.residual_norm(torch.cat(residual_inputs,1)))
        residual_payload = haar_synthesis(tuple(residual_coefficients.float().chunk(4,1)),size).to(current.dtype)
        background_image = observation + self.background_rgb(payload).float()
        residual_image = self.residual_rgb(residual_payload).float()
        # Neither prediction is defined from the other. Closure is NOT an identity.
        return payload,dict(background=background_image,residual=residual_image,observation=observation)


class RecoveryFre(nn.Module):
    def __init__(self,old,arm="mutual"):
        super().__init__()
        self.para1 = nn.Parameter(old.para1.detach().clone())
        self.para2 = nn.Parameter(old.para2.detach().clone())
        self.core = SplitReconstruction(old.para1.numel(),arm)

    def forward(self,image,current,return_aux=False):
        value = self.core(image,current,self.para1,return_aux)
        payload,aux = value if return_aux else (value,None)
        skip = self.para2*current
        self.core.latest_stats["skip_writeback_rms"] = skip.detach().float().square().mean().sqrt()
        result = skip+self.para1*payload
        return (result,aux) if return_aux else result

