"""The S1 model: dense GQA attention, the pre-norm block, the tied-head stack."""

from dormouse_train.model.block import Block, RMSNorm, SwiGLU
from dormouse_train.model.gqa import GQA
from dormouse_train.model.kda import KDA
from dormouse_train.model.model import DormouseModel, Projector
from dormouse_train.model.projections import LatentProjections

__all__ = [
    "GQA",
    "KDA",
    "Block",
    "DormouseModel",
    "LatentProjections",
    "Projector",
    "RMSNorm",
    "SwiGLU",
]
