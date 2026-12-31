import json, math, os, sys, time
from pathlib import Path
import numpy as np, torch
from dormouse_train.config_load import load_config
from dormouse_train.train.trainer import Trainer
from dormouse_train.data.bin import TokenBin

cfg_path=sys.argv[1]; out_json=sys.argv[2]
steps=int(sys.argv[3]) if len(sys.argv)>3 and sys.argv[3]!='-' else None
eval_windows=int(sys.argv[4]) if len(sys.argv)>4 else 64
config=load_config(cfg_path)
t0=time.time()
tr=Trainer(config, steps=steps)
tr.run()
print('TRAIN DONE wall_s', round(time.time()-t0,1), flush=True)
model=tr.model; device=tr.device
model.eval()
prior=getattr(model,'ena_eval_prior',None)
toks=TokenBin(config.data.heldout,'uint16')
BPT=4.589630126953125; LN2=math.log(2.0)
win_nats=[]
with torch.no_grad(), torch.autocast(device_type='cuda', enabled=False):
    for w in range(eval_windows):
        x,y=toks.eval_batch(w,1,2048)
        x,y=x.to(device),y.to(device)
        p=None
        if prior is not None:
            p=tuple(t[w*2048:(w+1)*2048] for t in prior)
        loss=model.loss(x,y,prior=p)
        win_nats.append(float(loss)*2048)
n=len(win_nats)*2048
res={'win_nats':win_nats,'eval_windows':eval_windows,'bpb':sum(win_nats)/(n*BPT*LN2),
     'nats_per_tok':sum(win_nats)/n,
     'ena_gate':(float(model.ena_gate)*float(model.ena_gate_scale)) if hasattr(model,'ena_gate') else None,
     'wall_s':time.time()-t0}
Path(out_json).write_text(json.dumps(res,indent=1))
print('FINAL', {k:v for k,v in res.items() if k!='win_nats'}, flush=True)
