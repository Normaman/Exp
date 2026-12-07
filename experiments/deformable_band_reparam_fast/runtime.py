"""Identical parameters/operator; cache constants, choose recomputation per scale.

Only fixed geometric tensors are cached, never features or learned fields.
No buffer/parameter keys are introduced, allowing strict native state loading.
"""
from collections import OrderedDict
import torch
from torch.utils.checkpoint import checkpoint
from experiments.deformable_band_fre.operators import bilinear_values, OFFSETS, CENTER
from experiments.deformable_band_reparam.operators import ReparameterizedFreRefine, AUDITS


class FastFreRefine(ReparameterizedFreRefine):
    def _apply(self, fn, recurse=True):
        if hasattr(self, '_geometry_cache'):
            self._geometry_cache.clear()
        return super()._apply(fn, recurse)

    def _geometry(self, value, start, stop):
        h,w=value.shape[-2:]
        key=(value.device.type,value.device.index,h,w,start,stop)
        cache=self._geometry_cache
        if key not in cache:
            y=torch.arange(start,stop,device=value.device).float()[None,None,:,None,None]
            x=torch.arange(w,device=value.device).float()[None,None,None,:,None]
            ay=y+self.point_offsets[:,0];ax=x+self.point_offsets[:,1]
            index=ay.clamp(0,h-1).long()*w+ax.clamp(0,w-1).long()
            valid=((ay>=0)&(ay<h)&(ax>=0)&(ax<w)&(self.center_mask==0))
            q=valid.float()/valid.sum(-1,keepdim=True).clamp_min(1)
            cache[key]=(ay,ax,index,q)
            if len(cache)>32:
                cache.popitem(last=False)
        else:
            cache.move_to_end(key)
        return cache[key]

    def _piece(self,value,prior,coefficients,offsets,start,stop):
        b,c,h,w=value.shape;g=self.groups
        with torch.autocast(device_type=value.device.type,enabled=False):
            move=offsets[...,start:stop,:].permute(0,1,4,5,2,3)
            ay,ax,index,q=self._geometry(value,start,stop)
            yy,xx=ay+move[...,0],ax+move[...,1]
            packed=value.float().reshape(b,g,c//g,h,w)
            samples=bilinear_values(packed,yy,xx)
            expanded=index.expand_as(yy).flatten(2).unsqueeze(2).expand(-1,-1,c//g,-1)
            fixed=packed.flatten(-2).gather(-1,expanded).reshape_as(samples)
            mass=self.neighbor_reference_mass*(self.audit_mode!='no_reparam')
            correction=(samples-fixed)*q.unsqueeze(2)*mass
            delta=coefficients[...,start:stop,:].permute(0,1,3,4,2).unsqueeze(2)
            center_prior=prior.float().expand(b,c,h,w)[...,start:stop,:].reshape(b,g,c//g,stop-start,w)
            weights=delta+center_prior[...,None]*self.center_mask
            return ((samples*weights).sum(-1)+correction.sum(-1)).reshape(b,c,stop-start,w)

    def _aggregate(self,value,prior,coefficients,offsets):
        height=value.shape[-2]
        chunk=self.row_chunk or height
        parts=[]
        for start in range(0,height,chunk):
            stop=min(start+chunk,height)
            def piece(v,p,a,d,start=start,stop=stop):
                return self._piece(v,p,a,d,start,stop)
            args=(value,prior,coefficients,offsets)
            if self._recompute and torch.is_grad_enabled() and any(t.requires_grad for t in args):
                parts.append(checkpoint(piece,*args,use_reentrant=False))
            else:
                parts.append(piece(*args))
        return torch.cat(parts,-2).to(value.dtype)

    def forward(self,current,low,high):
        if self.audit_mode not in AUDITS or current.shape!=low.shape or current.shape!=high.shape:
            raise ValueError('Aligned features and valid intervention required')
        spatial_prior,channel_prior=self.SpatialGate(high),self.ChannelGate(low)
        coefficients,offsets=self.sampling(current,low,high,self.audit_mode,True)
        restored_low=self._aggregate(low,spatial_prior,coefficients[:,0],offsets[:,0])
        restored_high=self._aggregate(high,channel_prior,coefficients[:,1],offsets[:,1])
        if self.collect_diagnostics:
            with torch.no_grad():
                js=[j for j in range(len(OFFSETS)) if j!=CENTER]
                neighbors=offsets[:,:,:,js]
                self.latest_stats=dict(offset_absmean=offsets.abs().mean(),offset_max=offsets.abs().max(),
                    offset_spatial_std=offsets.std((-2,-1),unbiased=False).mean(),
                    neighbor_coefficient_absmean=coefficients[:,:,:,js].abs().mean(),
                    center_coefficient_delta_absmean=coefficients[:,:,:,CENTER].abs().mean(),
                    low_value_change_rms=(restored_low.float()-(low*spatial_prior).float()).square().mean().sqrt(),
                    high_value_change_rms=(restored_high.float()-(high*channel_prior).float()).square().mean().sqrt(),
                    neighbor_offset_absmean=neighbors.abs().mean(),
                    neighbor_offset_spatial_std=neighbors.std((-2,-1),unbiased=False).mean(),
                    neighbor_reference_mass=self.neighbor_reference_mass.detach())
        return self.proj(restored_low+restored_high)


def install(net,settings):
    if set(settings)!={'row_chunk','checkpoint_levels'} or int(settings['row_chunk'])<0:
        raise ValueError('Invalid fast runtime settings')
    levels=settings['checkpoint_levels']
    if len(levels)!=len(set(levels)) or not set(levels)<={1,2,3}:
        raise ValueError('Invalid recomputation levels')
    for i in (1,2,3):
        core=getattr(net,f'fre{i}').frequency_refine
        if not isinstance(core,ReparameterizedFreRefine):
            raise TypeError('Requires the native reparameterized FreRefine')
        core.__class__=FastFreRefine
        core.row_chunk=int(settings['row_chunk'])
        core._recompute=i in levels
        core._geometry_cache=OrderedDict()
    return net


def restore_native(net):
    for i in (1,2,3):
        core=getattr(net,f'fre{i}').frequency_refine
        if isinstance(core,FastFreRefine):
            core._geometry_cache.clear()
            core.__class__=ReparameterizedFreRefine
            core.row_chunk=8
    return net
