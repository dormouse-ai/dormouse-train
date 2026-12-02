"""The S1 model: dense GQA attention, the pre-norm block, the tied-head stack."""

from dormouse_train.model.block import Block, RMSNorm, SwiGLU
from dormouse_train.model.gqa import GQA
from dormouse_train.model.model import DormouseModel

__all__ = ["GQA", "Block", "DormouseModel", "RMSNorm", "SwiGLU"]
