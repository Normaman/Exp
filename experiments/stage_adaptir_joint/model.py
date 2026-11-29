"""Same stage_adaptir architecture; a separate study namespace, not new modules."""
from experiments.stage_adaptir.model import AdaIR as Architecture
from experiments.stage_adaptir.model import PREFIX as ARCH_PREFIX,ARMS

PREFIX='stage_adaptir_joint_'
VERSION=1


class AdaIR(Architecture):
    def __init__(self,*args,configuration=PREFIX+'spectral',**kwargs):
        arm=configuration.removeprefix(PREFIX)
        if arm not in ARMS:raise ValueError('Choose spectral or dynamic joint adaptation')
        super().__init__(*args,configuration=ARCH_PREFIX+arm,**kwargs)
