"""Pixel-adaptive, channel-shared kernels with optional kernel-spectrum gains.

FFT acts on KxK KERNELS, not on image/feature spectra. Real radial masks
preserve conjugate symmetry. Both arms have identical parameters; the spatial
control uses the mean of the two gains, removing frequency selectivity only.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from net.model_original import LayerNorm


def apply_local_kernels(value, kernels, row_chunk=16, recompute=False):
    """Cross-correlate BCHW with BHWKK kernels, shared across channels.

    Row chunking avoids a full B*C*K*K*H*W unfold. During training the
    unfold/multiply is recomputed in backward instead of retaining each chunk.
    Replicate padding and FP32 accumulation are deliberate adaptation choices.
    """
    if value.ndim != 4 or kernels.ndim != 5:
        raise ValueError('Expected BCHW features and BHWKK kernels')
    b,c,h,w=value.shape
    if kernels.shape[:3] != (b,h,w) or kernels.shape[-1] != kernels.shape[-2]:
        raise ValueError('Kernel field does not match the features')
    k=kernels.shape[-1]
    if k%2 != 1 or row_chunk < 1:raise ValueError('Odd kernel and positive row chunk required')
    with torch.autocast(device_type=value.device.type,enabled=False):
        padded=F.pad(value.float(),(k//2,)*4,mode='replicate')
        outputs=[]
        def aggregate(patch,weight):
            rows=weight.shape[2]
            patches=F.unfold(patch,k).reshape(b,c,k*k,rows*w)
            return (patches*weight.reshape(b,1,k*k,rows*w)).sum(2).reshape(b,c,rows,w)
        for start in range(0,h,row_chunk):
            end=min(start+row_chunk,h)
            patch=padded[:,:,start:end+k-1,:]
            weight=kernels[:,start:end].float().reshape(b,end-start,w,k*k).permute(0,3,1,2)
            output=(checkpoint(aggregate,patch,weight,use_reentrant=False)
                    if recompute and torch.is_grad_enabled() else aggregate(patch,weight))
            outputs.append(output)
        return torch.cat(outputs,2).to(value.dtype)


class AdaptiveKernelOperator(nn.Module):
    """Same-capacity dynamic / spectral arms; bounded gains are NOT confidence."""
    MODES=('native','flat_groups','shuffle_gains','kernel_identity')

    def __init__(self,dim,arm='spectral',kernel_size=7,row_chunk=16):
        super().__init__()
        if arm not in ('dynamic','spectral') or kernel_size%2!=1 or kernel_size<3:
            raise ValueError('Unsupported dynamic-kernel design')
        self.arm,self.kernel_size,self.row_chunk=arm,kernel_size,row_chunk
        self.audit_mode='native'
        self.norm=LayerNorm(dim,'WithBias')
        self.kernel_generator=nn.Conv2d(dim,kernel_size**2,1)
        self.gain_generator=nn.Conv2d(dim,2,1)
        self.project_out=nn.Conv2d(dim,dim,1,bias=True)
        nn.init.zeros_(self.kernel_generator.weight);nn.init.zeros_(self.kernel_generator.bias)
        nn.init.zeros_(self.gain_generator.weight);nn.init.zeros_(self.gain_generator.bias)
        nn.init.dirac_(self.project_out.weight)
        nn.init.zeros_(self.project_out.bias)
        identity=torch.zeros(kernel_size,kernel_size)
        identity[kernel_size//2,kernel_size//2]=1
        self.register_buffer('identity_kernel',identity)
        fy=torch.fft.fftfreq(kernel_size)[:,None]
        fx=torch.fft.rfftfreq(kernel_size)[None,:]
        radius=(fy.square()+fx.square()).sqrt()
        # Equal-width radial intervals, not equal coefficient counts. DC is
        # included in the inner group; all coefficients are retained.
        low=(radius<=radius.max()/2).float()
        self.register_buffer('group_masks',torch.stack((low,1-low)))

    def kernel_field(self,feature):
        k=self.kernel_size
        with torch.autocast(device_type=feature.device.type,enabled=False):
            condition=self.norm(feature.float())
            residual=self.kernel_generator(condition).permute(0,2,3,1).reshape(*feature.shape[:1],*feature.shape[2:],k,k)
            # An identity-centered parameterization, not a permanent residual
            # feature branch. No bound is imposed on the learned signed kernel.
            kernels=residual+self.identity_kernel
            gains=2*self.gain_generator(condition).sigmoid().permute(0,2,3,1)
            if self.audit_mode=='shuffle_gains':
                gains=gains.roll((max(1,feature.shape[-2]//2),max(1,feature.shape[-1]//3)),(1,2))
            if self.audit_mode=='kernel_identity':
                return self.identity_kernel.expand_as(kernels)
            if self.arm=='dynamic' or self.audit_mode=='flat_groups':
                return kernels*gains.mean(-1)[...,None,None]
            spectrum=torch.fft.rfft2(kernels,norm='ortho')
            response=torch.einsum('bhwn,nij->bhwij',gains,self.group_masks)
            return torch.fft.irfft2(spectrum*response,s=(k,k),norm='ortho')

    def forward(self,feature):
        kernels=self.kernel_field(feature)
        # Functional fitting uses eval() with gradients too; keep its unfold
        # memory bounded just like formal training.
        output=apply_local_kernels(feature,kernels,self.row_chunk,recompute=torch.is_grad_enabled())
        return self.project_out(output)

    def diagnostics(self,feature):
        with torch.no_grad(),torch.autocast(device_type=feature.device.type,enabled=False):
            gains=2*self.gain_generator(self.norm(feature.float())).sigmoid()
            return dict(gain_mean=float(gains.mean()),spatial_gain_std=float(gains.std((-2,-1),unbiased=False).mean()),
                        group_gain_difference=float((gains[:,0]-gains[:,1]).abs().mean()))
