"""Compare frozen heldout greedy pass@1 before/after the self-play cycle."""
from __future__ import annotations
import json, collections, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path('/home/sehaxe/dormouse2/train/runs/sft_posttrain_fix3/rlvr_step0/fix3_step0_p1_t0.jsonl')
TASKS = Path('/home/sehaxe/dormouse2/train/data-agentic/tasks/tasks.jsonl')
new_path = Path(sys.argv[1])
tasks = {json.loads(l)['id']: json.loads(l) for l in TASKS.read_text().splitlines() if l.strip()}
old = {r['task']: r for r in (json.loads(l) for l in BASE.read_text().splitlines() if l.strip())}
new = {r['task']: r for r in (json.loads(l) for l in new_path.read_text().splitlines() if l.strip())}
assert set(old) == set(new) == {k for k, t in tasks.items() if t['split'] == 'heldout'}, (len(old), len(new))
old_ok = {k for k, r in old.items() if r['resolved']}
new_ok = {k for k, r in new.items() if r['resolved']}
fam = collections.defaultdict(lambda: {'tasks': 0, 'before': 0, 'after': 0})
for k in old:
    f = tasks[k]['family']; s = fam[f]
    s['tasks'] += 1; s['before'] += int(k in old_ok); s['after'] += int(k in new_ok)
out = {
    'tasks': len(old),
    'before_resolved': len(old_ok),
    'after_resolved': len(new_ok),
    'before_pass_at_1': len(old_ok) / len(old),
    'after_pass_at_1': len(new_ok) / len(new),
    'relative_lift': (len(new_ok) / len(new)) / (len(old_ok) / len(old)),
    'gate_1_5x': (len(new_ok) / len(new)) >= 1.5 * (len(old_ok) / len(old)),
    'newly_solved': sorted(new_ok - old_ok),
    'lost_previously_solved': sorted(old_ok - new_ok),
    'retained_of_before': len(old_ok & new_ok),
    'families': dict(sorted(fam.items())),
    'seconds_episode_sum': round(sum(float(r.get('seconds') or 0) for r in new.values()), 1),
}
print(json.dumps(out, indent=1))
HERE.joinpath('cycle1_eval_summary.json').write_text(json.dumps(out, indent=1))
