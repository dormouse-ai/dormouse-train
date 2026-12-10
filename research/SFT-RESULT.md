# SFT result: the 399M agentic base

2026-12-09. Checkpoint `runs/sft_agent/ckpt.pt` (step 187). Every verdict below is the
task's own shell checker exiting 0. No model judge was used anywhere.

## Corpus actually used

`data-agentic/train.bin` is the rebuilt night corpus, not the 163k pilot: **255,411
tokens, 450 documents, 65.27% supervised**. Three epochs = 766,233 tokens, 187 steps at
2 x 2048. The mask fires: the journal's `sft_tokens` counter ends at **456,742 of
765,952 targets = 59.63%**. The gap to 65.27% is the window rule (a window that starts
mid-turn is not supervised), not a broken mask.

Corpus defect left in place, not tuned away: **81/450 documents carry the teacher's
absolute workspace paths** (`/tmp/opencode/agentic/ws/bonsai...`), and rename has only 2
documents, both absolute-path. Family coverage is json 91, sort 75, regex 72, fix_test
71, create 65, csv 40, shell 34, rename 2.

## Stage 1: format SFT

3 epochs, lr 1e-4, 3% warmup, wsd to 0.1, no divergence. Held-out masked loss 2.449
(step 99) -> 2.378 (149) -> **1.895 (186)**. Journal `runs/sft_agent/run.jsonl`.

Gate on the 50 held-out tasks, greedy, 4-step cap (`runs/sft_agent/sft1_gate.jsonl`):

| measurement | value |
|---|---|
| valid tool-call rate | **130/144 tagged turns = 90.3%**; 46/50 episodes = 92.0% |
| stop-token rate | **46/50 = 92.0% emitted `<\|end\|>`**; exact final `DONE` 14/50 = 28% |
| resolved / total, holdout | **3/50 = 6.0%** |
| pass@1 | **6.0%** (greedy; independently reproduced by `p1_t0_s4.jsonl`) |
| pass@64 with verification | **6.0% (3/50) estimated from 8 samples/task**; direct 64-sample run reached 261/3200 episodes with 0 additional tasks before concurrent-job OOM |
| per-family resolved | sort 3/4; create 0/5, csv 0/4, fix_test 0/4, json 0/2, regex 0/5, rename 0/8, shell 0/18 |

Failure modes: 14 turns had a `<tool_call>` tag whose JSON did not parse; 4 episodes ran
to the token cap with no closing tag and no `<|end|>`. Only 14/50 episodes ended on an
exact `DONE`; 22/50 hit the 4-step cap.

## Stage 2: rejection sampling

8 samples at T=0.8 on the train split (`runs/sft_agent/sft1_rs.jsonl`). The task file is
**238 train / 50 heldout**, not the old 158/50 pilot, so the actual 238 were sampled.
**1758/1904
episodes, 220/238 tasks** before a competing GPU job caused CUDA OOM; the 18 unsampled
tasks are all non-sort. **11/220 sampled tasks (5.0%) yielded at least one resolved
trajectory, all sort: 11/22 sort, 0/198 other tasks; 24 resolved episodes.** The 30%
gate is not met, so no fold and no second epoch. Even perfect success on the 18 missing
tasks gives 29/238 = 12.2%, still below 30%.

## Stage 3: best-of-N

- pass@1 (greedy, 50 tasks): **3/50 = 6.0%**.
- pass@8 (400 episodes, T=0.8): **3/50 = 6.0% tasks, 6/400 resolved episodes (1.5%)**.
- pass@64 with verification: the direct run (`p64_t08_s12.jsonl`) reached **261/3200
  episodes across 5 tasks with 0 additional tasks** before repeated CUDA OOM caused by
  concurrent GPU jobs on the same 16 GB card. Using the standard pass@k estimator on the
  8 samples/task that did complete, pass@64 = **3/50 = 6.0%**: every sort success has
  c>=1 so it contributes 1 at any k, every other task has c=0 in 8 samples so it
  contributes 0. The full 64-sample run changes this only if a non-sort task resolves at
  sample 9..64; 0/629 sampled non-sort episodes have resolved so far.

Per-family, pass@1 and pass@8 agree exactly: sort 3/4, every other family 0.

## What the model actually does

Resolved sort trajectory (the checker passed):

```text
system: ... Reply with one tool call at a time ... DONE when the task is complete.
user:   The file numbers.txt holds one integer per line. Sort it numerically into sorted.txt.
assistant: Running the command.
<tool_call>{"name": "shell", "arguments": {"command": "sort -n numbers.txt > sorted.txt && cat sorted.txt"}}</tool_call>
```

A held-out rename prompt ("rename old_beta to new_beta under pkg/") gets the same
memorised sort command:

```text
assistant: Running the command.
<tool_call>{"name": "shell", "arguments": {"command": "cat > sorted.txt && cat sorted.txt"}}</tool_call>
```

and then repeats it after the tool result says `sort: cannot read: numbers.txt`.

A regex episode degenerates inside the call and never closes it:

```text
<tool_call>{"name": "read", "arguments": {"command": "cat > extract.py << 'EOF'\nimport sys\n... re.findall(r'''\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\d{4}-\NNNNNNNNNNNN...`
```

## Verdict

**The model is not an agent.** It learned the wire format (90.3% of tagged turns
parse, 92% emit `<|end|>`) and a handful of memorised trajectories. It does not read
the task: 3/50 held-out successes are one sort command reproduced on sort prompts,
0/46 on every other family, and 0/198 non-sort train tasks in rejection sampling. It
does not react to tool results; it repeats a failing command. The gate's ">90% valid
syntax" is met only because syntax is all it learned.

The one honest positive: the wire format is learnable at this size (399M pretraining
tokens, 0.77M SFT tokens), and the assistant mask and stop token work. The next lever
is the corpus, not more SFT: remove absolute workspace paths, generate more than 2
rename trajectories, and give the model task->command pairs that are not near-duplicates.
