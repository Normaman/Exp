"""Diagnostic control ONLY: prevent an empty original low-frequency rectangle.

Keep k=128, threshold network, hard rectangle, abs(ifft), all three original
cross-attentions and FreRefine. Clamp each half-size to at least one bin.
This is an explicit experimental floor, NOT a validated reconstruction of the
authors' intended mask and NOT proposed novelty. Never alter baseline A.
"""
import torch
from torch.nn import functional as F
from net.model_original import FreModule


class NonemptyMaskFreModule(FreModule):
    @classmethod
    def from_original(cls, module):
        dim=module.para1.shape[0]
        result=cls(dim,module.channel_cross_l.num_head,module.channel_cross_l.q.bias is not None)
        result.load_state_dict(module.state_dict(),strict=True)
        return result

    def low_mask(self, projected, n=128):
        b,_,h,w=projected.shape
        threshold=self.rate_conv(F.adaptive_avg_pool2d(projected,1)).sigmoid()
        mask=projected.new_zeros((b,1,h,w),dtype=torch.float32)
        for i in range(b):
            hh=max(1,int((h//n*threshold[i,0,0,0]).item()))
            hw=max(1,int((w//n*threshold[i,1,0,0]).item()))
            mask[i,:,max(0,h//2-hh):min(h,h//2+hh),max(0,w//2-hw):min(w,w//2+hw)]=1
        return mask

    def fft(self, image, n=128):
        projected=self.conv1(image)
        mask=self.low_mask(projected,n)
        spectrum=self.shift(torch.fft.fft2(projected,norm='forward',dim=(-2,-1)))
        high=torch.fft.ifft2(self.unshift(spectrum*(1-mask)),norm='forward',dim=(-2,-1)).abs()
        low=torch.fft.ifft2(self.unshift(spectrum*mask),norm='forward',dim=(-2,-1)).abs()
        return high,low
