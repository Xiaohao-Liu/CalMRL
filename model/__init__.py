from .vast import VAST
from .pmrl import PMRL
from .triangle import TRIANGLE
from .gram import GRAM
from .promrl_core import (
    ProMRL,
    ProMRL_3,
    ProMRL_KnowledgeBridger,
    ProMRL_MVAE,
    ProMRL_MoPoE,
    ProMRL_SMIL,
)
from .pmrl_PAMI import PMRL as PMRL_PAMI

model_registry = {
                    'pmrl':PMRL,
                    'triangle':TRIANGLE,
                    'gram':GRAM,
                    'promrl':ProMRL,
                    'promrl_3':ProMRL_3,
                    'promrl_mvae':ProMRL_MVAE,
                    'promrl_mopoe':ProMRL_MoPoE,
                    'promrl_smil':ProMRL_SMIL,
                    'promrl_kb':ProMRL_KnowledgeBridger,
                    'vast':VAST,
                    'pmrl_PAMI':PMRL_PAMI
                    }
