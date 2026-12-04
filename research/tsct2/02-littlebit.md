# LittleBit and sub-1-bit training by factorization

Sources: LittleBit arXiv:2506.13771 (NeurIPS 2025); LittleBit-2 arXiv:2603.00042 (ICML 2026); code `SamsungLabs/LittleBit`. Comparisons: BitNet b1.58 arXiv:2402.17764 and 2B4T arXiv:2504.12285; DBF arXiv:2505.11076; MDBF arXiv:2512.24545; NanoQuant arXiv:2602.06694; ParetoQ arXiv:2502.02631. PPL is WikiText-2.

## 1. Method

Each linear weight `W` in `R^{d_out x d_in}` becomes `W ~ U V^T`, with `U` in `R^{d_out x r}`, `V` in `R^{d_in x r}`, and both factors binarized: `U_s = sign(U)`, `V_s = sign(V)`. The latent is binary `±1`, not ternary. Magnitude comes from three FP16 scales: row `h` in `R^{d_out}`, column `g` in `R^{d_in}`, and latent `l` in `R^r`. The effective weight is `diag(h) U_s diag(l) V_s^T diag(g)`. Forward is two binary matmuls plus scaling per path.

A second parallel residual path fits `W - W_pri` with the same structure; the outputs are summed and both paths are trained jointly. No FP16 LoRA adapter; the residual path is counted.

Dual-SVID takes a truncated SVD, signs the factors, and uses rank-1 SVD of `|U'|` and `|V'|` for `h`, `g`, and `l`; the residual repeats this. LittleBit-2 adds Joint-ITQ, an orthogonal rotation learned on `[U; V^T]` to make latents bimodal; it folds into the factors.

Training is QAT from the pretrained FP16 model, not from scratch. Loss is `KL(output) + 10 * MSE(hidden)` against the teacher, 5 epochs on WikiText-2 plus C4. SmoothSign uses `sign` forward, `tanh(100x)` backward.

**BPW accounting.** For one layer with the residual path, `bits = 2r(d_out + d_in) + 32(d_out + d_in) + 32r`. The terms are two binary factor pairs at 1 bit each, FP16 `h`/`g` scales for both paths, and FP16 `l` scales. Divide by `d_out * d_in`. Without the residual path the path count halves. The code matches this, rounding `r` down to a multiple of 8 with floor 8.

The count includes both paths, all latents, and all FP16 scales. It excludes embeddings, `lm_head`, LayerNorm, and biases: only Transformer blocks are quantized. `b` is checkpoint storage, not runtime memory.

## 2. Results

| method | bpw (as defined) | model size | parity claim | evidence quality |
|---|---|---|---|---|
| LittleBit | 0.1-1.0 body-only, both paths plus scales; no embeddings/lm_head | Llama2-7B 0.63-1.19 GB at 0.1-0.8; 32B trained, 70B projected | No FP16 parity. Llama2-7B 1.0: 9.08 vs 5.47; 0.55: 10.47; 0.3: 12.00; 0.1: 15.92. Worse than OneBit 8.36 at 1.0 | NeurIPS 2025, code; 1.04-bpw repro 9.08/123.6 H100-h; no sub-1-bpw repro; 70B untrained |
| LittleBit-2 | same | same | Llama2-7B 1.0: 8.27 vs OneBit 8.36; Llama3-8B 1.0: 11.53 vs 13.09. No FP16 parity | ICML 2026, same authors, code; no independent repro |
| BitNet b1.58 | 1.58 body-only ternary; no embeddings (2B4T: 0.4 GB non-emb for 2B) | 3B: 9.91 vs 10.04 FP16 at 100B tokens; 2B4T average 54.19 vs Qwen2.5-1.5B 55.23 | FP16 parity at 1.58, same size, from scratch on 100B-4T tokens | High; open weights; not sub-1 |
| DBF | 1.0-2.3, two binary factors plus scales, PTQ plus PV | Llama2-7B body | 2.0: 6.09 vs 5.12; 1.0: 8.76. Near parity at 2.0, not 1.0 | arXiv plus code; best 2-bit evidence; 1.38B tokens, 4 A100-GPU-days; rank allocation 7.30 to 7.26 |
| NanoQuant | 1.0/0.55 PTQ low-rank binary plus scales | Llama2-7B 1.33 GB; Llama2-70B 5.75 GB at 1.0 | Llama2-7B 1.0: 8.85-10.34; 0.55: 16.66; 70B 1.0: 6.52 vs 3.32 | arXiv plus code; 2.1-2.5 H100-h; matches at 1.0, worse at 0.55 |

At 1.0 bpw LittleBit's 9.08 on Llama2-7B is close to BitNet b1.58 3B's 9.91, but BitNet matches its own FP16 baseline at 1.58 bpw while LittleBit does not. LittleBit's lowest parity claim is 1.0, against OneBit, not FP16. Below 1.0 it only beats STBLLM, whose nominal 0.55 costs 3.50 bpw stored.

Table 3 gives the all-in cost. For Llama2-7B (6.74B parameters), 0.55 nominal is 0.98 GB (1.16 bpw), 0.3 is 0.79 GB (0.94), 0.1 is 0.63 GB (0.75), 0.8 is 1.19 GB (1.41). Llama2-13B gives 0.93, 0.71, 0.52, and 1.20 bpw. The gap is FP16 embeddings and `lm_head`.

## 3. Post-hoc training and compute

LittleBit starts from a pretrained FP16 checkpoint but is not PTQ: it needs the teacher, full backward passes, and 5 epochs. It cannot start from random weights because SVD init and KD need a pretrained model.

The paper gives no GPU-hour table. NanoQuant's reproduction does: 1.04 bpw on Llama2-7B uses 196M tokens, 123.6 H100 GPU-hours, and reaches 9.08. Against NanoQuant's PTQ recipe (1.05M tokens, 2.1 H100-hours) that is 187x more data and 59x more GPU time. At 1.0 bpw NanoQuant's 9.01 matches 9.08 at that cost; below 1.0 QAT pulls ahead.

## 4. Follow-ups and criticisms

LittleBit-2 is the authors' own correction. It admits LittleBit trails OneBit at 1 bit (Llama2-7B 9.08 vs 8.36; Llama3-8B 16.30 vs 13.09) because SVD latents are coherent. Joint-ITQ closes the gap at 1.0, but not to FP16.

NanoQuant's authors reproduce LittleBit at 1.04 bpw and 9.08 and use it as the expensive-QAT baseline. Its criticism is explicit: binary QAT needs hundreds of millions or billions of tokens and multiple GPUs over days, and has not been demonstrated at 70B. LittleBit's 70B row is a memory projection, not a trained PPL.

MDBF, from Fujitsu, is an independent structural critique. After sign demodulation the factor magnitudes are confined to one rank-one envelope, so adding residual paths, as LittleBit does, is less bit-efficient than adding a rank-l envelope over shared sign bases. In its layer-wise PTQ table for Llama2-7B, the LittleBit format `(l=1,P=2)` gives 37.92 and 12.14 at 1.0 and 1.5 bpw, versus DBF's 27.96 and 9.81. Caveat: this is PTQ, not the trained model.

I found no independent reproduction below 1 bpw. The 0.55, 0.3, and 0.1 numbers are single-lab. The STBLLM comparison is nominal: STBLLM at 0.55 stores 3.50 bpw and at 0.7 stores 4.00 bpw, so "0.1 beats 0.7" compares against about 4 bpw of real storage. LittleBit still wins at lower actual bits, but the gap is overstated.

## 5. Related factorization below 2 bits

DBF is the strongest 2-bit factorization result. Two binary matrices with interleaved scales, no residual path, arbitrary bpw via the inner dimension: 6.09 PPL at 2.0 bpw on Llama2-7B against 5.12 dense, 8.76 at 1.0. This is the method to beat near 2 bits.

MDBF generalizes DBF with shared 1-bit sign bases and a rank-l real envelope. At 1.5 bpw it beats DBF on Llama3-8B (30.14 vs 35.62) but loses on Llama2-7B (10.50 vs 9.81). At 1.0 bpw all PTQ variants collapse: 28-38 PPL on Llama2-7B and over 1000 on Llama3-8B. Basis sharing helps at the margin, not as a QAT substitute.

NanoQuant is the practical PTQ route: low-rank binary factors plus ADMM and block reconstruction. It reaches 8.85-10.34 at 1.0 bpw on Llama2-7B in 2.1-2.5 H100-hours, essentially LittleBit's 9.08 at about 1/50 the compute. At 0.55 it is 16.66 versus 10.47, so QAT wins below 1.0.

ParetoQ supplies the bit-width evidence. Ternary 1.58, 2-bit, and 3-bit are tied on the size-quality frontier; binary is clearly worse. Its ternary 3B model is within 3.3 accuracy points of FP16. Fine-tuning from a pretrained model beats training ternary from scratch. Ternary packing is awkward: nominal 1.58 often costs 2 bits in storage unless sparsity is exploited.

I found no primary result combining ternary latents with low-rank factorization below 2 bpw; the working design is binary factors plus FP16 scales. For ternary, dense BitNet at 1.58 is the evidence-backed point.

## 6. What this means for 93.5M at 0.5-1.0 bpw on one GPU

Assume 93.5M total, 32k vocabulary, `d=768`, tied embeddings: embedding 24.6M (26%), body 68.9M. Untied doubles this.

**File size.** At 0.5 bpw the body is 4.3 MB; at 1.0 it is 8.6 MB. A tied FP16 embedding is 49.2 MB. Total: 53.5 MB at 0.5 and 57.8 MB at 1.0, or 4.6 and 4.9 bpw using `bpw = 8 * MB / params`. Untied: 103 and 107 MB (8.8 and 9.2 bpw). The 0.5-to-1.0 change moves the file by 8%. A 0.5-bpw all-in file (5.8 MB) needs embeddings at 0.5 bit/parameter; 4-bit embeddings give 16.6/20.9 MB, 2-bit give 10.5/14.8 MB. Scales add 20% at 0.5 bpw and 10% at 1.0.

**Training on one GPU.** It fits: about 0.5 GB of latent/optimizer state plus a 187 MB teacher; activations at sequence 2048 are a few GB. The code supports `--num_gpus=1`. Compute is about 1.7 H100-hours for 196M tokens: 5-15 hours on a 4090, or 1-3 hours with 20-50M tokens.

**Inference is the catch.** The released loader defaults to `fold=True`, baking scales into dense rank-`2r` FP16 matrices. At 768x768 and 0.5 bpw, `r` about 72 gives 442 KB per layer against 1.18 MB FP16 (2.7x); at 1.0 bpw it is 1.1x. The checkpoint stays that small only if signs remain packed with a binary GEMV kernel; the default path does not.

**Accuracy.** LittleBit's smallest tested model, OPT-1.3B, gives 20.33 vs 14.62 at 1.0 bpw (1.39x), 23.35 (1.60x) at 0.55. NanoQuant's Qwen3-0.6B gives 27.56 vs 12.66 at 1.0 (2.18x), 52.94 (4.18x) at 0.55. For 93.5M, plan for 2x PPL at 1.0 and 3-4x at 0.5, not parity.

**Practical target.** Use 1.0 bpw with LittleBit-2 ITQ and KD, quantize embeddings to 4 or 2 bits, and count every byte. Below 1 bpw, compare against a 1.58-bit dense ternary model at the same total bytes; at 93.5M, ternary may be better.

**Bottom line.** Nominal bpw is not file size: FP16 embeddings set a 4.6-4.9 bpw floor. One-GPU QAT is easy; the hard parts are embedding quantization, 2-4x PPL loss, and a packed kernel. LittleBit is post-hoc QAT, not PTQ; its 123.6 H100-hours for 7B is 60x a PTQ baseline.
