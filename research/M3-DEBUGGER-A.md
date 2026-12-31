## RE-DEBUGGER-A post-optimizer (2026-12-13, wt/v3-m3-attn vs 9ce144a)
1. Suite rerun (PYTHONPATH=wt/src, app venv, threads2, deselect CUDA-bf16): 43 passed, 1 skipped (tests/test_kda.py:462 missing ckpt), 1 deselected (test_the_eager_forward_runs_under_cuda_bf16_autocast) — exact match, no delta.
2. `_chunkwise` probes (chunk64/gamma32): T65 LoudError "a 65-token forward does not tile chunk=32: 1 tokens are left over. Escape: pad the window to a multiple of 32, or build KDA with a chunk that divides it" (kda.py:287-293); T127 same form, "31 tokens are left over", Escape multiple of 32.
3. `run()` same template at kda.py:168-174 but tile=chunk: T65 chunk=64/1 left over, T127 chunk=64/63 left over, Escape multiple of 64 — form harmonized, numbers tile-relative (optimizer quoted `_chunkwise` figures).
4. Valid lengths: `_chunkwise` T64/T128 finite, maxdiff vs recurrent 2.2e-15/2.7e-15, vs numpy delta-rule 2.0e-15/2.7e-15; `run()` T64/T128 finite, shapes correct — unchanged.
5. bool() BLOCKED-BY-CONTRACT stands: `if not capturing and bool(self._alpha_floor_hit):` byte-identical, old kda.py:185 -> new :180 (header -5), no hunk touches it; `test_the_alpha_clamp_counter_is_per_forward` 1 passed by name.
6. Tests untouched: `git diff 9ce144a --stat -- tests` empty; sole modified file src/dormouse_train/model/kda.py (15+/15-).
7. Confinement hunks (old->new): docstring :7-8->7, :15-20->14-17; finfo-inline :50-51->47, top-inline :58-59->54 (precedence preserved); `_write` docstring -1 :261; LOW#2 guard +7 at :292->287-293; `_chunks` docstring :314-315->315. No kernel-math/state-dict/API change.
8. LOW (info): guard sits after FLA shortcut kda.py:273-282, so CUDA-FLA direct `_chunkwise` bypass unprobed on CPU; eager/run harmonization verified. No other finding.
Verdict: **PASS (A-postopt)** — optimizer edit-pass claims reproduce exactly.
