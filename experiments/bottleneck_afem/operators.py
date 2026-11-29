"""AdaptIR-inspired modules with identity-preserving insertion initialization.

This is a transfer adaptation, not official AdaptIR code. RFEM uses Haar
analysis/synthesis and depth-wise 7x7 convolutions; AFEM changes the spectra
of pixel-wise kernels, NOT image bands. No learnable zero residual gamma.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net.model_original import LayerNorm
from experiments.adaptive_kernel.operators import apply_local_kernels


def haar_analysis(x,filters):
    h,w=x.shape[-2:]
    x=F.pad(x,(0,w%2,0,h%2),mode='replicate')
    return F.conv2d(x,filters,stride=2,groups=x.shape[1]),(h,w)


def haar_synthesis(x,filters,size):
    channels=x.shape[1]//4
    value=F.conv_transpose2d(x,filters,stride=2,groups=channels)
    return value[...,:size[0],:size[1]]


class ReceptiveFieldExpansion(nn.Module):
    """Two wavelet levels by default: 24->12->6 at 192px AdaIR training.

    Different filters per channel/subband/level. Base convolution starts as
    identity; ALL wavelet-branch convolutions start at zero. Their gradients
    are not blocked by another zero projection or gamma.
    """
    def __init__(self,channels,depth=2):
        super().__init__()
        if channels<1 or depth<1:raise ValueError('Positive channels/depth required')
        self.channels,self.depth=channels,depth
        haar=torch.tensor([[[1,1],[1,1]],[[1,-1],[1,-1]],
                           [[1,1],[-1,-1]],[[1,-1],[-1,1]]],dtype=torch.float32)/2
        self.register_buffer('haar_filters',haar[:,None].repeat(channels,1,1,1))
        self.base=nn.Conv2d(channels,channels,7,padding=3,groups=channels)
        nn.init.dirac_(self.base.weight,groups=channels);nn.init.zeros_(self.base.bias)
        self.levels=nn.ModuleList([nn.Conv2d(4*channels,4*channels,7,padding=3,groups=4*channels)
                                  for _ in range(depth)])
        for layer in self.levels:nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def forward(self,feature):
        with torch.autocast(device_type=feature.device.type,enabled=False):
            value=feature.float();refined=[];sizes=[]
            for layer in self.levels:
                bands,size=haar_analysis(value,self.haar_filters)
                refined.append(layer(bands));sizes.append(size)
                # Recurse through the ORIGINAL LL, not the zero-init branch.
                value=bands.reshape(bands.shape[0],self.channels,4,*bands.shape[-2:])[:,:,0]
            carry=None
            for bands,size in zip(reversed(refined),reversed(sizes)):
                bands=bands.reshape(bands.shape[0],self.channels,4,*bands.shape[-2:])
                low=bands[:,:,0] if carry is None else bands[:,:,0]+carry
                bands=torch.cat((low.unsqueeze(2),bands[:,:,1:]),2).flatten(1,2)
                carry=haar_synthesis(bands,self.haar_filters,size)
            output=self.base(feature.float())+carry
        return output.to(feature.dtype)


class IdentityAdaptiveFrequency(nn.Module):
    """AFEM as an identity-centered *effective kernel*, not an auxiliary branch.

    Effective K = I + dK. Compute dK spectrally as FFT(residual) +
    FFT(I+residual) * delta_gain to make initialization EXACTLY zero, rather
    than subtracting an FFT/IFFT round-trip of I. It is algebraically the
    ordinary group-modulated full kernel minus I; output is x + dK (*) x.
    """
    MODES=('native','flat_groups','shuffle_gains','bypass_afem')

    def __init__(self,channels,kernel_size=7,row_chunk=16):
        super().__init__()
        if kernel_size<3 or kernel_size%2!=1:raise ValueError('Odd kernel >=3 required')
        self.kernel_size,self.row_chunk=kernel_size,row_chunk
        self.norm=LayerNorm(channels,'WithBias')
        self.kernel_generator=nn.Conv2d(channels,kernel_size**2,1)
        self.gain_generator=nn.Conv2d(channels,2,1)
        for layer in (self.kernel_generator,self.gain_generator):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        identity=torch.zeros(kernel_size,kernel_size);identity[kernel_size//2,kernel_size//2]=1
        self.register_buffer('identity_kernel',identity)
        fy=torch.fft.fftfreq(kernel_size)[:,None];fx=torch.fft.rfftfreq(kernel_size)[None,:]
        radius=(fy.square()+fx.square()).sqrt();low=(radius<=radius.max()/2).float()
        self.register_buffer('group_masks',torch.stack((low,1-low)))
        self.audit_mode='native'

    def correction_kernels(self,feature):
        k=self.kernel_size;b,_,h,w=feature.shape
        with torch.autocast(device_type=feature.device.type,enabled=False):
            condition=self.norm(feature.float())
            residual=self.kernel_generator(condition).permute(0,2,3,1).reshape(b,h,w,k,k)
            delta_gain=2*self.gain_generator(condition).sigmoid().permute(0,2,3,1)-1
            if self.audit_mode=='shuffle_gains':
                delta_gain=delta_gain.roll((max(1,h//2),max(1,w//3)),(1,2))
            if self.audit_mode=='flat_groups':delta_gain=delta_gain.mean(-1,keepdim=True).expand_as(delta_gain)
            response=torch.einsum('bhwn,nij->bhwij',delta_gain,self.group_masks)
            spectrum=torch.fft.rfft2(residual,norm='ortho')
            base=torch.fft.rfft2(self.identity_kernel+residual,norm='ortho')
            return torch.fft.irfft2(spectrum+base*response,s=(k,k),norm='ortho')

    def forward(self,feature):
        if self.audit_mode=='bypass_afem':return feature
        correction=apply_local_kernels(feature,self.correction_kernels(feature),self.row_chunk,
                                       recompute=torch.is_grad_enabled())
        return feature+correction

    def diagnostics(self,feature):
        with torch.no_grad(),torch.autocast(device_type=feature.device.type,enabled=False):
            gains=2*self.gain_generator(self.norm(feature.float())).sigmoid()
            return dict(gain_mean=float(gains.mean()),spatial_gain_std=float(gains.std((-2,-1),unbiased=False).mean()),
                        group_gain_difference=float((gains[:,0]-gains[:,1]).abs().mean()))


class BottleneckEnhancement(nn.Module):
    MODES=('native','bypass_all','bypass_rfem','bypass_afem','flat_groups','shuffle_gains')

    def __init__(self,channels,use_rfem):
        super().__init__()
        self.rfem=ReceptiveFieldExpansion(channels,depth=2) if use_rfem else nn.Identity()
        self.afem=IdentityAdaptiveFrequency(channels)
        self.audit_mode='native'

    def set_audit_mode(self,mode):
        if mode not in self.MODES:raise ValueError(mode)
        self.audit_mode=mode
        self.afem.audit_mode=mode if mode in self.afem.MODES else 'native'

    def forward(self,feature):
        if self.audit_mode=='bypass_all':return feature
        expanded=feature if self.audit_mode=='bypass_rfem' else self.rfem(feature)
        return self.afem(expanded)
