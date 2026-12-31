import json, math, sys
import numpy as np
arm_path, out_path = sys.argv[1], sys.argv[2]
base = json.load(open('/home/sehaxe/dormouse2/wt-ecrd/runs/baseline_eval_windows.json'))
arm = json.load(open(arm_path))
LN2 = math.log(2.0)
res = {'arm_path': arm_path, 'cgw_info': arm.get('cgw_info'), 'streams': {}}
for key in ('agentic', 'contract64'):
    a = arm[key]
    b = base[key]
    la = np.array(a['per_window_loss'], dtype=np.float64)
    lb = np.array(b['per_window_loss'], dtype=np.float64)
    assert la.shape == lb.shape, (key, la.shape, lb.shape)
    bpt = a['bytes_per_token']
    d = la - lb
    n = len(d)
    mean_d = float(d.mean())
    se_d = float(d.std(ddof=1) / math.sqrt(n))
    mean_d_bpb = mean_d / LN2 / bpt
    se_bpb = se_d / LN2 / bpt
    # paired t and normal 95% CI
    ci_lo = mean_d_bpb - 1.96 * se_bpb
    ci_hi = mean_d_bpb + 1.96 * se_bpb
    t = mean_d / se_d if se_d > 0 else float('inf')
    res['streams'][key] = {
        'windows': n,
        'tokens': n * 2048,
        'baseline_bpb': b['bpb'],
        'arm_bpb': a['bpb'],
        'delta_bpb': a['bpb'] - b['bpb'],
        'paired_delta_bpb': mean_d_bpb,
        'paired_se_bpb': se_bpb,
        'paired_ci95': [ci_lo, ci_hi],
        'paired_t': t,
        'windows_better': int((d < 0).sum()),
        'baseline_nats': b['mean_loss'],
        'arm_nats': a['mean_loss'],
        'delta_nats': a['mean_loss'] - b['mean_loss'],
    }
json.dump(res, open(out_path, 'w'), indent=1)
print(json.dumps(res, indent=1))
