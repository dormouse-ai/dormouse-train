import json, math, os, sys, time
from pathlib import Path
import torch
from dormouse_train.config_load import load_config
from dormouse_train.train.trainer import Trainer
from dormouse_train.data.bin import TokenBin

cfg_path = sys.argv[1]
config = load_config(cfg_path)
t0 = time.time()
tr = Trainer(config)
tr.run()
print("TRAIN DONE wall_s", round(time.time() - t0, 1), flush=True)
model = tr.model
device = tr.device
model.eval()
LN2 = math.log(2.0)

def window_losses(tokens, batches, seq_len):
    out = []
    with torch.autocast(device_type=device.type, enabled=False), torch.no_grad():
        for index in range(batches):
            x, y = tokens.eval_batch(index, config.train.batch, seq_len)
            x, y = x.to(device), y.to(device)
            out.append(float(model.loss(x, y)))
    return out

def summary(losses, bpt):
    mean = sum(losses) / len(losses)
    return {
        "windows": len(losses),
        "per_window_loss": losses,
        "mean_loss": mean,
        "bytes_per_token": bpt,
        "bpb": mean / LN2 / bpt,
    }

seq_len = config.model.seq_len
agentic = TokenBin(config.data.heldout, config.data.dtype)
bpt_a = config.train.bytes_per_token
mpath = Path(str(config.data.heldout) + ".json")
if mpath.exists():
    raw = json.loads(mpath.read_text())
    if isinstance(raw.get("bytes_per_token"), (int, float)):
        bpt_a = float(raw["bytes_per_token"])
contract_path = "/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin"
contract = TokenBin(contract_path, config.data.dtype)
bpt_c = 4.589630126953125
res = {
    "cfg": cfg_path,
    "cgw_info": tr.cgw_info,
    "agentic": summary(window_losses(agentic, config.train.eval_batches, seq_len), bpt_a),
    "contract64": summary(window_losses(contract, 64, seq_len), bpt_c),
    "wall_s": time.time() - t0,
}
out = Path(config.train.out)
out.mkdir(parents=True, exist_ok=True)
(out / "eval_windows.json").write_text(json.dumps(res, indent=1))
(out / "cgw_info.json").write_text(json.dumps(tr.cgw_info, indent=1))
print("FINAL", {k: (v["bpb"] if isinstance(v, dict) and "bpb" in v else v) for k, v in res.items() if k != "cgw_info"}, flush=True)
print("CGW", tr.cgw_info, flush=True)
