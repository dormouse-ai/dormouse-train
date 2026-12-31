# IMAGE-GEN-16GB: what generative image model this one-card lab can actually build/train

Date: 2026-12-18. Read-only design; this file is the only artifact written. Tags: **MEASURED** = local file/command/journal on this box; **ESTIMATE** = arithmetic from named inputs; **PAPER** = primary literature, not re-run here; **DESIGN** = proposal/judgment.

## 0. Verdict (one screen)

**General text-to-image from scratch is impossible on this card** for data, compute, and code reasons at once: affordable disk holds ~1M 512px pairs (MEASURED 58 GB free / ESTIMATE 50 KB per 512px WebP), DiT-XL/2-class ImageNet-256 training is 1.79B image exposures (PAPER) = 209-747 days at this card's 15-35.7 TFLOP/s (ESTIMATE), and v3 has no VAE, no diffusion code, no image tokenizer, no working image readout (MEASURED).

**Narrow synthetic-data generators are buildable**, but only one direction is product-grade: **inverse screenshot->HTML with a re-render roundtrip verifier** (code generation, not diffusion; needs a text pretrained 650M checkpoint + frozen image encoder). Image-space diffusion is defensible only as small conditional asset generators (glyphs, sprites, textures) or synthetic-degradation restoration; **direct HTML->screenshot is dominated by Chromium itself** (MEASURED 15.4 pages/s single worker) and is a testbed, not a product.

**First experiment (DESIGN):** 2 GPU-h pixel-space flow-matching DiT (~12M) on 64x64 compositional glyph cards, CPU-built in ~10 min from owned fonts; pass/fail on held-out char x font SSIM and template-classifier glyph identity; kill = no extension, no VAE, no engine work.

## 1. Local state, verified today

| item | finding | tag |
|---|---|---|
| engine image-gen code | `wt-v3/src` has no diffusion/flow/VAE/VQ/UNet code (search hits only comments); `RESEARCH50-diffusion-heads.md` is LLM masked-diffusion **draft heads**, not image diffusion; `wt-v3/sandbox/dormouse_sandbox/vision.py` is a 2-layer `Projector` MLP only | MEASURED |
| vision path | v3 has no encoder/image input; prior native-tower gates failed (real 3.807 vs blank 3.808 nat, exact 0; 1024-tok smoke real 6.42 vs blank 6.65, exact 0/500); OCR specialist v6 unseen exact 9.57% / CER 0.434 | MEASURED (MULTIMODAL-V1-SPEC, OCR-SPECIALIST) |
| python libs | system `/usr/bin/python3` 3.14: PIL 12.3.0, numpy, matplotlib 3.11.2, fontTools 4.66.1; `train/.venv`, `wt-v3/.venv`: torch yes, PIL no, diffusers no, torchvision no | MEASURED |
| cached weights | `~/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth` 346 MB; no CLIP/LPIPS/VAE cached; HF hub cache 4.2 MB | MEASURED |
| render tools | `/usr/bin/chromium` 159.0.8154.58; `tesseract` 5.5.5; `rsvg-convert`, `convert`/`magick`, `ffmpeg`, node 26.15 | MEASURED |
| chromium speed | cold `--headless --screenshot` 1024x768: 3.0 pages/s (333 ms/page); persistent CDP navigate+PNG: 15.4 pages/s (65 ms/page, 11 KB PNG simple page) | MEASURED (this session) |
| PIL speed | 512x512 21-line PNG: 57.3 img/s, 17.5 ms/img, 5.9 KB; prior: 39.6 img/s 512px, 500/s 256px cards, 117-219/s 512x64 strips, 79-97/s 512px UI scenes | MEASURED |
| fonts | 1,029 `fc-list` entries, 660 families, 939 ttf/otf files, 911 files under `/usr/share/fonts`; 26 train / 9 unseen families already curated for OCR | MEASURED (OCR-SPECIALIST) |
| image files | 2,114 png/jpg/webp total incl. worktrees; 1,456 under `train/runs`, 362 under `wt*`; 168 owned outside worktrees/runs (38 counted in NATIVE-MULTIMODAL); no natural-image corpus | MEASURED |
| synthetic image sets | `train/data-ocr-smoke` 6,000+500 512x512 greyscale uint8 npy (1.6 GB); `train/runs/ocr_specialist/data` 16,000+512+512 512x64 strips (542 MB) | MEASURED |
| disk / card | `/home` 58 GB free (59 GB brief); RTX 5070 Ti 16 GB, 999 MiB used, 1% util at read time; bf16 dense 90.5 TF, fp4 483 TF, 729 GB/s; 650M LLM 35.7 TFLOP/s effective (39.4% bf16) | MEASURED (df, nvidia-smi, plans) |
| network | 1.18 MB/s single stream = 102 GB/day = 11.8 h per 50 GB | MEASURED / ESTIMATE |

Compute convention below: training FLOPs = ~6*N*T (fwd+bwd matmuls; attention adds ~5-20% for T<=1024); effective 20 TFLOP/s nominal, 15-30 TFLOP/s range for new image code (ESTIMATE anchored to MEASURED 35.7 TFLOP/s on the fused LLM stack; a fresh eager DiT has no fused kernels or graph). 1 GPU-h at 20 TF = 72,000 TFLOP = 7.2e16 FLOP.

## 2. General text-to-image from scratch: impossible, with numbers

### 2.1 Data: pairs, licences, download

| quantity | number | tag |
|---|---|---|
| 1M pairs at 512px (~50 KB WebP/JPEG, range 25-100 KB) | 50 GB (25-100 GB) = 12 h download at 1.18 MB/s; ~entire 58 GB disk | ESTIMATE |
| 10M pairs | 500 GB = 4.9 days download; 8.6x disk | ESTIMATE |
| 100M pairs | 5 TB = 49 days download; 85x disk | ESTIMATE |
| 1B pairs (SD-class scale) | 50 TB = 490 days download; 850x disk | ESTIMATE / PAPER (SD1.x on LAION ~2B pairs, from memory) |
| what fits 58 GB | ~1.2M 512px images, or ~2.9M 256px (~20 KB) | ESTIMATE |
| compute vs network | 675M DiT at 256px consumes 55.6 img/s = 2.8 MB/s (20 TF) > 1.18 MB/s; network caps 23.6 img/s; 58 GB disk caps ~5.9 h per unique 1.2M-image epoch | ESTIMATE |
| licences | clean: CC0 / CC-BY with per-file manifest; Openverse CC0 filter is the named local fallback (NATIVE-MULTIMODAL: PASS by construction); LAION/DataComp are URL lists to web images (copyright unclear); ImageNet is non-commercial research terms + class labels only, no captions; COCO terms unverified; SD weights/data not redistributable-clean | MEASURED (docs) / PAPER / DESIGN |

Data requirement is not 1M pairs: class-conditional DiT-XL/2 trained 7M steps x batch 256 = 1.79B exposures on ImageNet-256 (~1400 epochs of 1.28M) [PAPER, from memory]; even a 100M-exposure run is 78 epochs of a 1.28M-image set and needs 5 TB at 50 KB. Text-to-image needs >=100M-1B pairs [PAPER]. Local real-image supply: 168 owned PNGs (MEASURED) = 0.0002% of the smallest useful corpus.

### 2.2 Compute at our rates

| architecture (class) | params | tokens T | train TFLOP/img | img/s at 20 TF (15-30) | exposure time | tag |
|---|---:|---:|---:|---:|---|---|
| pixel DiT 64^2, patch 4 | 15M | 256 | 0.025 | 800 (600-1200) | 2.88M img/GPU-h | ESTIMATE |
| latent DiT 512^2, VAE 8x, patch 4 (64^2x4 latent) | 100M + 20-40M VAE | 256 | 0.15 | 133 (100-200) | 480k img/GPU-h | ESTIMATE |
| latent DiT 256^2, patch 2 (32^2x4 latent) | 675M | 256 | 1.0 | 20 (15-30) | 72k img/GPU-h | ESTIMATE |
| latent DiT 512^2, patch 2 (64^2x4 latent) | 675M | 1024 | 4.0 | 5 (3.75-7.5) | 18k img/GPU-h | ESTIMATE |
| VQ-AR 512^2 (VQ 8x -> 1024-4096 tokens) | 300M + VQ 50M | 1024-4096 | 2-7 | 3-10 | 10k-36k img/GPU-h | ESTIMATE |
| DiT-XL/2 reference (256^2, patch 2) | 675M | 256 | 0.36-0.7 | 28-83 | DiT-XL full 1.79B = 209-747 days | PAPER (118.6 GFLOP fwd, 675M, 7M steps; from memory) / ESTIMATE |
| SD-class 512^2 T2I, 1B pairs | 675M-2B | 1024 | 4+ | 5-10 | 1B pairs = 3.2-6.3 years at 20 TF | ESTIMATE / PAPER |

- 30 days on this card (20 TF) = 5.2e19 FLOP = 144M DiT-XL/2-256 exposures = 8% of the DiT-XL schedule; data = 7.2 TB = 124x disk, 70 days download. Not close to convergence.
- VRAM is **not** the wall: a 675M DiT with T=256 at batch 16 (4,096 tok/step) fits like our 650M LLM at 8,192 tok/step (10.07 GiB peak MEASURED) -> ~8-10 GiB ESTIMATE; 512^2 T=1024 at batch 4-8 is the same token budget. A frozen VAE (~84M, 0.6 GB bf16) fits too. The wall is data + FLOPs + missing code (VAE/VQ, flow trainer, sampler) MEASURED.
- fp4 (483 TF) does not rescue this: training FLOPs stay 6ND (research note), backward is bf16-limited (~81 TF MEASURED), and no image kernels exist; even 90.5 TF ideal would cut 209-747 days only to 83-295 days.

### 2.3 Architecture verdict

- **Latent diffusion / DiT + flow matching**: only credible family at 512^2 (LDM 8x VAE; DiT adaLN-Zero; SD3 MMDiT rectified flow). Needs a VAE (no code, no weights) plus a ~10-60 GPU-h VAE train on the same corpus (ESTIMATE) before DiT steps; from scratch on 256^2 at 675M is ~7-25 months.
- **Pixel diffusion**: avoid VAE, viable only at <=64-128^2 (T=256-1024); 512^2 pixel patch 8 = 4096 tokens = 4x latent cost and quadratic attention (~16x attention FLOPs) -> not viable.
- **Pixel/VQ AR** (DALL-E, VQGAN, ImageGPT, MaskGIT, VAR): needs VQ tokenizer training + sequential/masked sampling; FLOPs/image worse than DiT at equal params; DALL-E's 12B AR + 250M pairs (PAPER, from memory) is out of reach by 3-4 orders of magnitude. VAR's next-scale prediction is the cheapest AR variant but still needs tokenizer + corpus.
- **Class-conditional ImageNet (no text)**: still 209-747 days for DiT-XL/2 and ImageNet licences don't cover commercial use; not a shortcut.

## 3. Narrow synthetic-data generators (images + labels free)

Shared model reference: tiny pixel flow DiT 10-15M at 64^2 (T=256, 0.025 TFLOP/img, 800 img/s at 20 TF); small latent DiT 30-100M + VAE 20-40M at 256/512^2 (T=256, 0.05-0.2 TFLOP/img, 100-400 img/s); restoration U-Net/DiT 5-30M at 128-256^2 (0.01-0.05 TFLOP/img, 400-2000 img/s). All CPU render rates below are for system python3/Chromium; labels are exact by construction. Hours are GPU-h at 20 TF (range x0.67-1.33 for 15-30 TF), excluding new trainer/VAE code (ESTIMATE/DESIGN).

| generator task | data supply + render rate | params; TFLOP/img; img/s | training hours (example) | pre-registered gate / kill | product value |
|---|---|---|---|---|---|
| **HTML/CSS -> screenshot** (conditional page generator) | programmatic DOM/CSS trees (headers, cards, tables, forms, SVG); Chromium 15.4 pages/s single MEASURED, 150-300 pages/s on 24 workers ESTIMATE; 1M pages 0.9-1.9 h CPU, 11-40 GB PNG at 1024x768 (or stream, 0 disk) | latent DiT 100M + VAE 30M; 0.15 TFLOP; 133/s | 10M exposures = 21 h; 5M = 10.4 h | gate: held-out layout-seed bbox IoU >= 0.8 and Tesseract text CER <= 0.10 and element-mask IoU >= 0.7; kill if <= template-copy baseline or CER > 0.5 (unreadable glyphs) | LOW as product: Chromium renders exactly and faster (MEASURED); use as testbed/data only |
| **SVG/code -> diagram** | random flowcharts/graphs/plots (matplotlib, SVG + rsvg-convert/chromium), 100-500/s ESTIMATE; labels = node/edge spec | latent DiT 30-50M 256^2 or pixel DiT 15M 64-128^2; 0.05-0.1 TFLOP; 200-400/s | 10M exposures = 7-14 h | gate: edge/bbox F1 >= 0.8, label CER <= 0.10, constraint validity (acyclic, edges hit nodes) >= 0.95; kill if constraint validity < 0.7 or code-render baseline always wins | LOW-MEDIUM; inverse diagram->code is the useful direction |
| **Font/glyph sheets** | 660 families; PIL 117-219/s strips MEASURED, 500/s cards MEASURED; compositional split by held-out (char, font) pairs; 1M cards < 1 h CPU | pixel DiT 10-15M 64^2; 0.025 TFLOP; 800/s (2 GPU-h = 5.8M exposures) | 10M = 3.5 h; 100M = 35 h | gate: held-out char x font SSIM >= 0.75 AND 95-way glyph template-ID >= 90%; shuffled-condition ID <= 10%; kill if nearest-neighbour baseline scores >= model or sample collapse | MEDIUM as OCR/vision data generator; LOW standalone product |
| **Sprites/pixel art** | procedural sprites (symmetric masks, palettes, frames, classes), ~1,000+/s CPU ESTIMATE; exact pixel labels | pixel DiT 5-15M 32^2/64^2; 0.006-0.025 TFLOP; 800-3000/s | 10M exposures = 1-3.5 h | gate: palette validity >= 99%, symmetry/constraint satisfaction >= 95%, conditional completion above baseline; kill on mode collapse or palette violations > 5% | LOW-MEDIUM (niche assets); good discrete-pixel testbed |
| **Textures** | procedural shaders (noise/Voronoi/bricks/weave/metal) + params; ~100-1000/s CPU ESTIMATE; tileable by construction | pixel DiT 15-50M 64-128^2 or latent 50M 256^2; 0.03-0.15 TFLOP; 130-650/s | 10M exposures = 4-21 h | gate: wrap-boundary error <= in-tile neighbour error (tileability), spectrum/statistics match held-out shader family; kill on visible seams or mode collapse | MEDIUM (game/material assets) |
| **Editing/restoration, synthetic degradations** (denoise, deblur, 4x SR, JPEG, scratches, inpainting) | degrade owned/synthetic images (noise, blur, downscale, JPEG, masks); 100s-1000s pairs/s CPU ESTIMATE; exact GT pairs; licences = input source (synthetic = clean) | small U-Net/DiT 5-30M on 128-256^2 crops; 0.01-0.05 TFLOP; 400-2000/s | 10M pairs = 1.4-7 h; 100M = 14-70 h | gate: PSNR >= classical baseline (bicubic/median/Wiener) +1.5 dB and SSIM >= baseline +0.02 on held-out degradation families; kill if synthetic-only overfit (no gain on held-out degradations) | HIGHEST among image-space tasks (scan/photo cleanup); verifiable GT, no aesthetic claim |
| **Inverse screenshot -> HTML** (adjacent, code-gen not diffusion) | 100k-1M synthetic pages + DOM/bbox labels, same Chromium farm; 1M in ~1-2 h ESTIMATE; 1-5 GB HTML+meta | 650M LLM + frozen encoder ~86M + projector ~3M (DINOv2 ViT-B/14 346 MB already cached MEASURED) | 100M tokens = 3.04 GPU-h; 500M = 15.2 GPU-h at 9,146 tok/s MEASURED | verifier re-renders generated HTML in Chromium and compares to input: gate SSIM >= 0.85 + normalized text edit distance <= 0.10 + DOM tag F1 >= 0.7 on held-out pages; kill if <= Tesseract text-dump (unseen exact 38.7%, CER 0.213 MEASURED) + template baseline or vision delta < 1 nat (prior P1 gate) | HIGH (design-to-code, UI regression synthesis); needs 650M text checkpoint + working image readout (neither on disk today MEASURED) |

Notes: (1) Disk for 1M 1024x768 pages = 11-40 GB renders + 1-5 GB code (ESTIMATE); at 512x512 ~5-15 GB; streaming render avoids storage since CPU (150-300 pages/s) outruns GPU consumption (<=133 img/s). (2) Your 48 threads are 24 cores; budget 24 render workers, not 48 (SMT contention, ESTIMATE). (3) All narrow tasks share one missing asset: a small VAE/VQ tokenizer at 512^2; pixel-space at <=128^2 or 256^2 patch 8 avoids it. (4) HTML->screenshot is strictly dominated by Chromium as a renderer; the only defensible image-space products are restoration and procedural asset models.

## 4. First decisive cheap experiment: IMG-0 (<=2 GPU-h, CPU data build, DESIGN)

**Question:** can a from-scratch flow-matching image generator learn a compositional, exactly-verifiable synthetic task on this card at acceptable throughput/VRAM, and is it worth any VAE/engine work? This tests the new-model path (no diffusion code exists) on owned data, zero external licences. All numbers in this section are DESIGN targets unless marked; timings are ESTIMATE at 20 TFLOP/s.

- **Data (CPU, ~10 min ESTIMATE):** 200k train + 2k val 64x64 greyscale glyph cards rendered with system python3 PIL from host fonts (26 train families); condition = (char, font, style), target = canonical rendered glyph; **split by held-out (char, font) pairs** (~20% combos ESTIMATE) so retrieval cannot win; background/jitter/style augmentation; store uint8 `.npy` (~0.8 GB ESTIMATE) + JSONL manifest (seed, font, char, split). Render at >=500 cards/s ESTIMATE -> 200k in <7 min ESTIMATE. No download, no external licence.
- **Model (throwaway `train/tools/` proto, no v3 src change; DESIGN):** pixel-space rectified-flow/flow-matching DiT, ~12M params (d=384, 8 blocks), 64x64 patch 4 = 256 tokens, adaLN-Zero conditioning on char/font embeddings, ~50 Euler steps at sample. Train at 20 TF ESTIMATE: 0.025 TFLOP/img -> 800 img/s -> **5.8M exposures in 2 GPU-h (~29 epochs of 200k)**; eval sampling ~500 val images x 50 steps = 25x forward cost ~ 0.3 min ESTIMATE.
- **Pre-registered gates (DESIGN thresholds; evaluated on val split, all external anchors):**
  - G1 (mechanism/training): step-50 measured throughput >= 400 img/s and peak <= 14.5 GiB; if >1.2x projected wall or OOM, abort and re-plan once.
  - G2 (primary quality): held-out char x font SSIM >= 0.75 AND 95-way glyph template-identity top-1 >= 90% (MSE/correlation to rendered glyph prototypes, independent of the model).
  - G3 (conditioning control): same metrics with shuffled conditions must give identity <= 10%, SSIM <= 0.50.
  - G4 (sample works): multi-seed samples differ (pixel variance > 0) and pass G2 for >=90% of seeds; deterministic-target SSIM per sample reported with n and CI.
  - Baselines that must lose: per-pixel conditional mean (collapse) and nearest-seen-glyph retrieval. If a plain conditional CNN/autoencoder (non-generative) beats the DiT at equal FLOPs on this deterministic task, record it and do not pay for diffusion sampling.
- **Kill:** if G2 fails at 2 GPU-h (after one allowed restart only for a code bug), close image generation at this lab: spend no GPU-h on VAE/DiT/engine work; redirect to synthetic renderers + inverse HTML once the 650M text checkpoint exists. **Pass:** authorize a 2-4 GPU-h follow-up on one product-capable arm only: restoration/editing (exact GT pairs, PSNR/SSIM gate vs classical baseline) or 256^2 latent with a small VAE; no broad T2I work either way.

## 5. What the user must decide / provide (DESIGN; numbers carry ESTIMATE/MEASURED as tagged)

1. **Licence policy:** accept synthetic-only (owned fonts, PIL/Chromium renders; audit font licences for redistribution only if font files ship) or approve a bounded real-image corpus. If real: only CC0/CC-BY with per-file URL, licence, sha, access date; 1M 512px pairs = 50 GB (ESTIMATE) = 12 h at 1.18 MB/s (MEASURED rate); no LAION/ImageNet/COCO without explicit legal sign-off (DESIGN).
2. **Product priority:** inverse screenshot->HTML (HIGH value; needs a retained 650M text checkpoint + frozen encoder/projector; 3-15 GPU-h for 100-500M tokens) vs restoration tool vs procedural asset generators.
3. **GPU window:** 2 GPU-h serialized via gpulock; confirm no co-tenant jobs (MEASURED co-tenancy costs +/-20% rate).
4. **Metric dependencies:** first experiment needs no new packages (numpy/PIL system python3; torch in train/.venv, bridge via `.npy`). If LPIPS/CLIP proxies are wanted later: torchvision/lpips not installed (MEASURED); CLIP ViT-B/32 weights ~350 MB = ~5 min at 1.18 MB/s ESTIMATE; DINOv2 ViT-B/14 already cached locally (346 MB MEASURED); Tesseract 5.5.5 and SSIM need no download.
5. **Code location:** approve a throwaway proto under `train/tools/` for IMG-0; v3 engine changes only after a gate passes.

## 6. Literature (all PAPER; primary only; [V] verified/known exact entry, [U] from memory — re-check before external citation)

- **DiT:** Peebles & Xie, "Scalable Diffusion Models with Transformers", arXiv:2212.09748 (ICCV 2023) [V]. Numbers cited above (675M/130M, 118.6/23.0 GFLOPs, 7M steps x 256, ImageNet 256 FID 2.27) are from memory [U]; GFLOP convention needs checking against the paper before quoting as FLOPs.
- **Latent diffusion:** Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models", arXiv:2112.10752 (CVPR 2022) [V]; 8x downsampled latent, U-Net cross-attention, LAION subsets [U for exact dataset sizes].
- **Flow matching:** Lipman et al., "Flow Matching for Generative Modeling", arXiv:2210.02747 (ICLR 2023) [V]; Liu et al., "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow", arXiv:2209.03003 [V]; Esser et al., "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis" (SD3), arXiv:2403.03206 (ICML 2024) [V]; 8B/2B MMDiT [U].
- **DALL-E / Imagen:** Ramesh et al., "Zero-Shot Text-to-Image Generation", arXiv:2102.12092 (ICML 2021) [V]; 12B AR transformer + dVAE, 250M pairs [U]. Ramesh et al., "Hierarchical Text-Conditional Image Generation with CLIP Latents", arXiv:2204.06125 [V]. Saharia et al., "Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding" (Imagen), arXiv:2205.11487 (NeurIPS 2022) [V]; frozen T5-XXL text encoder, U-Net, 460M internal + LAION-400M [U].
- **Pixel autoregressive / tokenizers:** van den Oord et al., "Neural Discrete Representation Learning" (VQ-VAE), arXiv:1711.00937 [V]; Esser et al., "Taming Transformers for High-Resolution Image Synthesis" (VQGAN), arXiv:2012.08512 [V]; Chen et al., "Generative Pretraining from Pixels" (ImageGPT), arXiv:2002.02939 [V]; Chang et al., "Masked Generative Image Transformer" (MaskGIT), arXiv:2202.04200 [V]; Tian et al., "Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction" (VAR), arXiv:2404.02905 [V]. Also Ho et al., DDPM, arXiv:2006.11239 [V].
- **UI synthesis / code from screenshots:** Beltramelli, "pix2code: Generating Code from a Graphical User Interface Screenshot", arXiv:1705.07962 [V]; Si et al., "Design2Code: How Far Are We From Automating Front-End Engineering?", arXiv:2403.03163 [V]; Deka et al., "Rico: A Mobile App Dataset for Building Data-Driven Design Applications", UIST 2017 (DOI not verified) [U]; WebSight (HuggingFace, 2023) HTML->screenshot dataset/model blog, not peer-reviewed — verify size/licence before use [U]; "Screen2Words", arXiv:2103.02329 [V].
- **Metrics:** Wang et al., "Image Quality Assessment: From Error Visibility to Structural Similarity", IEEE TIP 2004, DOI 10.1109/TIP.2003.819861 [V]; Zhang et al., "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric" (LPIPS), arXiv:1803.11259 [V]; Heusel et al., "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium" (FID), arXiv:1706.08500 [V]; Radford et al., CLIP, arXiv:2103.00020 [V]. SSIM should be implemented on luma with a fixed window and external numpy anchor, per repo rule.

## 7. Bottom line

- Not buildable: general text-to-image from scratch (>=100M-1B pairs, 5-50 TB, 49-490 days download, 7+ months GPU for ImageNet-class DiT, 3-6 years for SD-class; no VAE/DiT code). Do not start.
- Buildable now on CPU with zero external data: Chromium/PIL/SVG synthetic render farms (150-300 pages/s 1024x768 ESTIMATE on 24 workers; 1M pages 11-40 GB) and exact verifiers (re-render, SSIM, Tesseract CER, DOM F1).
- Buildable on card: tiny pixel flow DiT (10-15M) for glyphs/sprites/textures in 1-7 GPU-h per 10M exposures; restoration U-Net/DiT 5-30M in 1.4-7 GPU-h per 10M pairs; 650M inverse screenshot->HTML in 3-15 GPU-h once a text checkpoint and image readout exist.
- Next action: run IMG-0 (2 GPU-h) after user confirms licence policy and product priority.
