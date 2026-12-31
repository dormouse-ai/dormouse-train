import sys
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT = Path('/home/sehaxe/dormouse2/wt-v3')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'research/rotquant'))
from dormouse_train.config_load import load_config
from dormouse_train.model import moe as moe_mod, quant as quant_mod
from dormouse_train.model.model import DormouseModel
import rotquant_screen as rqs

def dense_ternary_forward(self, x):
    return F.linear(x, self.weight, self.bias)

cfg = load_config(ROOT / 'research/latentmoe/bisect_scc0.toml')
torch.manual_seed(1234)
model_b = DormouseModel(cfg.model, init_seed=7, paired_init=True)
orig_effective = moe_mod._StackedExperts.effective_weights
def dense_effective(self, dtype):
    if self.kind == 'ternary':
        return (self.gate_weight.to(dtype), self.up_weight.to(dtype), self.down_weight.to(dtype))
    return orig_effective(self, dtype)
quant_mod.NativeTernaryLinear.forward = dense_ternary_forward
moe_mod._StackedExperts.effective_weights = dense_effective
gen = torch.Generator().manual_seed(2026)
tokens = torch.randint(0, cfg.model.vocab, (1, 64), generator=gen)
out_b = model_b(tokens)
loss_b = (out_b.float().pow(2).mean())
loss_b.backward()
grads_b = {n: p.grad.detach().clone() for n, p in model_b.named_parameters() if p.grad is not None and n in ('embed.a', 'embed.b', 'norm.weight')}
print('loss_b', float(loss_b))
del model_b, out_b, loss_b
rqs.install('had64', rotate_router=False, global_rot=False)
model_a = DormouseModel(cfg.model, init_seed=7, paired_init=True)
out_a = model_a(tokens)
loss_a = (out_a.float().pow(2).mean())
print('loss_a', float(loss_a))
loss_a.backward()
for n in ('embed.a', 'embed.b', 'norm.weight'):
    p = dict(model_a.named_parameters())[n]
    d = float((p.grad.detach() - grads_b[n]).abs().max())
    ref = float(grads_b[n].abs().max())
    print(n, 'grad max_abs_diff', d, 'refmax', ref)
