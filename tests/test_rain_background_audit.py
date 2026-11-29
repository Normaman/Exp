import numpy as np
from experiments.rain_background_audit import fields, align


def test_detects_damage_to_originally_clean_structure():
    target=np.zeros((24,24,3),dtype=np.float32)
    target[:,12:,:]=1
    exact,mask=fields(target,target,target,2)
    damaged,_=fields(target,target,np.full_like(target,.5),2)
    assert mask.any()
    assert exact['restored_background_mse']==0
    assert damaged['restored_background_mse']>.1


def test_rain_neighbourhood_is_excluded_and_crop_is_centered():
    target=np.zeros((24,24,3),dtype=np.float32);target[:,12:]=1
    rainy=target.copy();rainy[:,11:13]=.5
    _,mask=fields(rainy,target,target,2)
    assert not mask[:,10:14].any()
    image=np.arange(26*26).reshape(26,26)
    assert np.array_equal(align(image,(24,24)),image[1:25,1:25])
