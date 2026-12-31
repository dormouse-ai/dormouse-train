import json, math, sys
import numpy as np
BPT=4.589630126953125; LN2=math.log(2.0); TOK=131072
def load(p): return json.load(open(p))
base=load('/tmp/opencode/ena-wt/baseline_eval.json')
main=load('/tmp/opencode/main_result.json')
shuf=load('/tmp/opencode/shuffled_result.json')
def summ(name, arm):
    bn=np.array(base['win_nats']); an=np.array(arm['win_nats'][:64])
    assert len(an)==64
    dn=an-bn
    dbpb=float(dn.sum()/(TOK*BPT*LN2))
    wdbpb=dn/(2048*BPT*LN2)
    se=float(wdbpb.std(ddof=1)/math.sqrt(64))
    mean=float(wdbpb.mean())
    rng=np.random.default_rng(0)
    boots=[]
    for _ in range(10000):
        idx=rng.integers(0,64,64)
        boots.append(dn[idx].sum()/(TOK*BPT*LN2))
    lo,hi=np.percentile(boots,[2.5,97.5])
    return {'name':name,'bpb':float(an.sum()/(TOK*BPT*LN2)),'nats_per_tok':float(an.sum()/TOK),
            'delta_bpb':dbpb,'delta_window_mean':mean,'delta_se':se,'ci95':[float(lo),float(hi)],
            'gate_final':arm.get('ena_gate')}
res={'baseline':{'bpb':base['bpb'],'nats_per_tok':base['nats_per_token']},
     'main':summ('main',main),'shuffled':summ('shuffled',shuf)}
# gate trajectory from journals
def gate_traj(path):
    out=[]
    try:
        for line in open(path):
            r=json.loads(line)
            if r.get('kind')=='eval': out.append((r.get('step'),r.get('ena_gate'),r.get('bpb'),r.get('loss')))
    except FileNotFoundError: pass
    return out
res['gate_traj_main']=gate_traj('/dev/shm/ena_run_main/run.jsonl')
res['gate_traj_shuf']=gate_traj('/dev/shm/ena_run_shuf/run.jsonl')
print(json.dumps(res,indent=1))
json.dump(res,open('/tmp/opencode/ena_stats.json','w'),indent=1)
