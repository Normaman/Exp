"""Channel relations from matching states; values remain restoration payloads.

These are learned matching states, NOT guaranteed clean features. No spatial
NxN attention, labels, expert routing, or permanent legacy restoration branch.
"""
import copy
import torch
from torch import nn
import torch.nn.functional as F
from net.model_original import LayerNorm


class StateUpdate(nn.Module):
    """Native current representation plus a zero-initialized learned innovation.

The zero initialization protects decoder Q/K at migration; it is NOT a gate
on the attention output. The innovation receives gradients immediately.
"""
    def __init__(self, dim):
        super().__init__()
        hidden = max(8, dim//4)
        self.current = nn.Conv2d(dim, hidden, 1)
        self.history = nn.Conv2d(dim, hidden, 1, bias=False)
        self.local = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.out = nn.Conv2d(hidden, dim, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, base, history=None, mode='native'):
        if mode == 'structure_off':
            return base
        value = self.current(base)
        if history is not None and mode != 'no_history':
            if history.shape != base.shape:
                raise ValueError('Align state resolution/channels before updating')
            if mode == 'shuffle_history':
                history = history.roll((max(1,base.shape[-2]//2),max(1,base.shape[-1]//2)),(-2,-1))
            value = value+self.history(history)
        return base+self.out(F.gelu(self.local(F.gelu(value))))


def channel_aggregate(q, k, v, heads, temperature, weights=None):
    b,c,h,w = v.shape
    reshape = lambda t:t.reshape(b,heads,c//heads,h*w)
    q,k,v = map(reshape,(q,k,v))
    q,k = F.normalize(q,dim=-1),F.normalize(k,dim=-1)
    logits = (q@k.transpose(-2,-1))*temperature
    attention = logits.softmax(-1) if weights is None else weights(logits)
    return (attention.to(v.dtype)@v).reshape(b,c,h,w)


class ConditionedAttention(nn.Module):
    """Preserve the trained MDTA/TKSA projections, split their input sources."""
    def __init__(self, previous):
        super().__init__()
        self.core = copy.deepcopy(previous)

    def forward(self, payload, state):
        c = payload.shape[1]; core = self.core
        # Grouped depthwise filters do not mix Q/K and V. Slicing therefore
        # preserves the original operator when state == payload.
        qk = F.conv2d(state,core.qkv.weight[:2*c],
                      None if core.qkv.bias is None else core.qkv.bias[:2*c])
        qk = F.conv2d(qk,core.qkv_dwconv.weight[:2*c],
                      None if core.qkv_dwconv.bias is None else core.qkv_dwconv.bias[:2*c],
                      padding=1,groups=2*c)
        v = F.conv2d(payload,core.qkv.weight[2*c:],
                     None if core.qkv.bias is None else core.qkv.bias[2*c:])
        v = F.conv2d(v,core.qkv_dwconv.weight[2*c:],
                     None if core.qkv_dwconv.bias is None else core.qkv_dwconv.bias[2*c:],
                     padding=1,groups=c)
        q,k = qk.chunk(2,1)
        weights = core.attention_weights if hasattr(core,'attention_weights') else None
        return core.project_out(channel_aggregate(q,k,v,core.num_heads,core.temperature,weights))

    def diagnostics(self):
        return self.core.diagnostics() if hasattr(self.core,'diagnostics') else {}

    def set_sparse_progress(self, fraction):
        self.core.set_sparse_progress(fraction)

    @property
    def _progress(self):
        return self.core._progress


class ConditionedBlock(nn.Module):
    def __init__(self, previous):
        super().__init__()
        self.norm1 = copy.deepcopy(previous.norm1)
        self.norm2 = copy.deepcopy(previous.norm2)
        self.ffn = copy.deepcopy(previous.ffn)
        self.attn = ConditionedAttention(previous.attn)
        self.state_update = StateUpdate(previous.attn.qkv.in_channels)

    def forward(self, feature, history, mode='native'):
        normalized = self.norm1(feature)
        state = self.state_update(normalized,history,mode)
        feature = feature+self.attn(normalized,state)
        feature = feature+self.ffn(self.norm2(feature))
        return feature,state


class FrequencyAggregation(nn.Module):
    """Replace both FreRefine and the final legacy cross-aggregation."""
    def __init__(self, previous):
        super().__init__()
        dim = previous.para1.shape[0]
        legacy = previous.channel_cross_agg
        self.norm = LayerNorm(dim,'WithBias')
        self.state_update = StateUpdate(dim)
        self.payload = nn.Conv2d(2*dim,dim,1,bias=True)
        # A warm, non-random sum projection; this does NOT reproduce the
        # removed gates, so bounded fitting is still required and audited.
        with torch.no_grad():
            self.payload.weight.copy_(previous.frequency_refine.proj.weight.repeat(1,2,1,1)*.5)
            self.payload.bias.copy_(previous.frequency_refine.proj.bias)
        self.q = copy.deepcopy(legacy.q); self.q_dwconv = copy.deepcopy(legacy.q_dwconv)
        self.k = nn.Conv2d(dim,dim,1,bias=legacy.kv.bias is not None)
        self.v = nn.Conv2d(dim,dim,1,bias=legacy.kv.bias is not None)
        self.k_dwconv = nn.Conv2d(dim,dim,3,padding=1,groups=dim,bias=legacy.kv_dwconv.bias is not None)
        self.v_dwconv = nn.Conv2d(dim,dim,3,padding=1,groups=dim,bias=legacy.kv_dwconv.bias is not None)
        with torch.no_grad():
            for layer,old,start in ((self.k,legacy.kv,0),(self.v,legacy.kv,dim),
                                    (self.k_dwconv,legacy.kv_dwconv,0),(self.v_dwconv,legacy.kv_dwconv,dim)):
                layer.weight.copy_(old.weight[start:start+dim])
                if layer.bias is not None:layer.bias.copy_(old.bias[start:start+dim])
        self.project_out = copy.deepcopy(legacy.project_out)
        self.temperature = nn.Parameter(legacy.temperature.detach().clone())
        self.heads = legacy.num_head

    def forward(self, feature, low, high, history=None, mode='native'):
        state = self.state_update(self.norm(feature),history,mode)
        q = self.q_dwconv(self.q(state)); k = self.k_dwconv(self.k(state))
        v = self.v_dwconv(self.v(self.payload(torch.cat((low,high),1))))
        output = self.project_out(channel_aggregate(q,k,v,self.heads,self.temperature))
        return output,state


def structure_descriptor(target, size):
    """GT-only signed local contrast gradients; shared by ALL five tasks.

Training target for matching-state readouts, not a claim of a clean-state
decomposition or a guaranteed reliability label. No test-image masks.
"""
    with torch.autocast(device_type=target.device.type,enabled=False):
        gray = F.interpolate(target.detach().float().mean(1,keepdim=True),size=size,mode='area')
        kernel = gray.new_tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])/8
        kernels = torch.stack((kernel,kernel.T))[:,None]
        gradient = F.conv2d(F.pad(gray,(1,1,1,1),mode='replicate'),kernels)
        energy = F.avg_pool2d(gradient.square().sum(1,keepdim=True),5,1,2).add(.0004).sqrt()
        return (gradient/energy).tanh()
