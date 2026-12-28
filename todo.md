Engineering Implementation Roadmap: MoE-Routed Top-K Sparse Dictionary Transformer

Principles
- **Fail-Fast Methodology**: Validate mathematical correctness and gradient flow on synthetic or micro-data before executing full dataset training.
- **Strict Time Boxing**: Every sub-task is scoped to 2 to 4 hours of execution.
- **Hardware Co-Design Validation**: Verify latency speedup using hardware profiling before scaling batch sizes.
- Progress notes, results, blockers, and next steps for every task: [progress.md](./progress.md).

Phase 0: Infrastructure & Synthetic Environment Setup
- [x] Task 0.1: Synthetic Harness & Tensor Generator (2 hrs) ([progress](./progress.md#task-01))
  - Implement `tests/toy_harness.py` generating mock low-quality inputs $X \in \mathbb{R}^{B \times C \times H \times W}$ ($B=2, H=64, W=64$).
  - Generate mock dictionary matrix $D \in \mathbb{R}^{M \times d}$ ($M=256, d=64$).
  - Reference: `docs/01_architecture_overview.md#tensor-shapes--dimensions`
  - Verification: Shapes verified and generation takes 0.0008 sec after PyTorch import. End-to-end startup exceeds 2 sec on CPU due to PyTorch import; GPU runtime verification is deferred.
- [x] Task 0.2: Automated Gradient & Shape Profiler (2 hrs) ([progress](./progress.md#task-02))
  - Implement a check script (`tests/check_grad.py`) that captures model outputs, runs `loss.backward()`, and asserts non-zero, non-NaN gradients across all trainable weights.
  - Verification: `pytest tests/check_grad.py` passes without error.

Phase 1: Dense Dictionary Cross-Attention Baseline
- [x] Task 1.1: Dense Key/Value Projection Module (3 hrs) ([progress](./progress.md#task-11))
  - Build `models/modules/dict_attention.py` implementing offline key/value projections: $K_D = D W_K$, $V_D = D W_V$.
  - Implement linear reduction ratio $r=4$ for key/query projections.
  - Reference: `docs/01_architecture_overview.md#dense-dictionary-cross-attention`
  - Verification: Assert output tensor shape is $X_{\text{out}} \in \mathbb{R}^{B \times N \times d}$.
- [x] Task 1.2: Un-sparsified Dense Softmax Cross-Attention (3 hrs) ([progress](./progress.md#task-12))
  - Implement standard scaled dot-product affinity: $\alpha = \text{Softmax}\left(\frac{Q_X K_D^\top}{\tau \sqrt{d_k}}\right) V_D$.
  - Add temperature scaling factor $\tau = \tau_0 \cdot \frac{\log(M)}{\log(M_0)}$.
  - Reference: `docs/03_topk_sparsification_gradients.md#temperature-scaling`
  - Verification: Perform 50 optimization steps on toy dataset; assert training loss strictly decreases.

Phase 2: Mixture-of-Experts (MoE) Dictionary Partitioning
- [x] Task 2.1: Partitioned Expert Dictionary Initialization (3 hrs) ([progress](./progress.md#task-21))
  - Implement `models/modules/moe_dict.py` partitioning dictionary memory into $E=4$ expert banks $\{D_1, D_2, D_3, D_4\} \in \mathbb{R}^{\frac{M}{E} \times d}$.
  - Add support for both static pre-computed projections and optional dynamic residual refinement.
  - Reference: `docs/02_moe_dictionary_routing.md#expert-dictionary-partitioning`
  - Verification: Confirm parameter count matches $M \times d$ exactly without memory duplication.
- [x] Task 2.2: Degradation-Aware Routing Network $\mathcal{G}(X)$ (4 hrs) ([progress](./progress.md#task-22))
  - Build gating module in `models/modules/router.py` using global spatial pooling + 2-layer MLP with Gaussian noise jitter $\epsilon \sim \mathcal{N}(0, \sigma^2)$.
  - Implement both Image-Level and Token-Level routing paths.
  - Reference: `docs/02_moe_dictionary_routing.md#routing-network-formulation`
  - Verification: Verify router outputs top-$E_{\text{act}}$ sparse gating weights $g_{i,e}$ summing to 1.0.
- [x] Task 2.3: Auxiliary Load-Balancing Loss Module (2 hrs; conditional, pending confirmation) ([progress](./progress.md#task-23))
  - Code coefficient of variation loss $\mathcal{L}_{\text{aux}} = w_{\text{aux}} \cdot \left(\text{CV}(\text{Imp})^2 + \text{CV}(\text{Load})^2\right)$ in `models/losses/balance_loss.py`.
  - Reference: `docs/02_moe_dictionary_routing.md#auxiliary-load-balancing-loss`
  - Verification: Test with artificial 100% single-expert gating inputs; verify $\mathcal{L}_{\text{aux}} > 0.5$.
  - Observation: With the specified $w_{\text{aux}}=0.01$, the implemented loss is 0.06 for this case; the raw CV sum is 6.0. A test-only $w_{\text{aux}}=0.1$ yields 0.6. User confirmation of the authoritative threshold/weight is pending; see [progress](./progress.md#task-23).

Phase 3: Top-$K$ Sparsification & Differentiable Backpropagation
- [x] Task 3.1: Hard Top-$K$ Masking & Sparse Indexing (3 hrs) ([progress](./progress.md#task-31))
  - Implement hard thresholding operator in `models/modules/topk_select.py` setting all non-top-$k$ unnormalized affinity scores to $-\infty$.
  - Collapse value aggregation to gather only top-$k$ rows.
  - Reference: `docs/03_topk_sparsification_gradients.md#hard-top-k-forward-pass`
  - Verification: Confirm sparse softmax affinity has exactly $k$ non-zero elements per query row.
- [x] Task 3.2: Differentiable Backward Pass (STE & Perturbed Gumbel) (4 hrs) ([progress](./progress.md#task-32))
  - Wrap the Top-$K$ operator in a custom PyTorch `torch.autograd.Function` implementing the Straight-Through Estimator (STE) and Perturbed Top-$K$ fallback.
  - Reference: `docs/03_topk_sparsification_gradients.md#differentiable-gradient-estimators`
  - Verification: Run `torch.autograd.gradcheck` on mock scores; confirm non-zero gradients flow back to $W_Q$ and dictionary parameters.

Phase 4: Micro-Validation & Overfitting Smoke Test
- [ ] Task 4.1: Micro-Dataset Data Pipeline (3 hrs; cached Colab benchmark ran but missed target) ([progress](./progress.md#task-41))
  - Implement `data/micro_loader.py` loading exactly 10 high-resolution images (from DIV2K).
  - Add `scripts/download_div2k.py` to download/extract the first 10 DIV2K training-HR images on Colab.
  - Add synthetic degradations: Gaussian noise ($\sigma=25$), bicubic downsampling ($4\times$), and synthetic rain streaks.
  - Verification: DataLoader yields corrupted and clean pairs in $<100$ ms.
  - Status: Loader and downloader were exercised on ten real DIV2K images in Colab. Uncached warmed means were 241.2 ms/pair (noise), 181.1 ms/pair (4x SR), and 201.9 ms/pair (rain). After adding the decoded CPU uint8 cache, the T4 benchmark means were 178.56 ms (noise), 81.32 ms (4x SR), and 133.94 ms (rain); only SR meets the <100 ms mean criterion. `loader_benchmark.json` was inspected in the downloaded archive; see [progress](./progress.md#task-41).
- [ ] Task 4.2: 10-Image Micro-Overfitting Test (4 hrs; Colab run completed, PSNR acceptance not met) ([progress](./progress.md#task-42))
  - Run 200 training epochs of the complete MoE Top-$K$ model on the 10 micro images using $L_1$ reconstruction loss + $\mathcal{L}_{\text{aux}}$.
  - Verification: Reconstruction PSNR must reach $\ge 29.5\text{ dB}$, confirming model capacity and optimization stability.
  - Status: The original 200-epoch run reached 28.6012 dB fixed-crop and 29.3414 dB tiled full-image PSNR. A follow-up T4 run at `d=96` with the tokenwise affine head reached 28.6143 dB fixed-crop and 29.3415 dB tiled; neither meets 29.5 dB. The results archive is downloaded and retained locally. Next, compare the parallel multi-scale dilation head at `d=96` using a separate output directory and otherwise unchanged experiment settings; see [progress](./progress.md#task-42).

Phase 5: Hardware-Aware Acceleration via Fused Triton Kernel (100% complete; final closure per user direction; performance caveat documented)
- [x] Task 5.1: Triton Kernel Block-Tile Layout & SRAM Loader (4 hrs) ([progress](./progress.md#task-51))
  - Create `kernels/fused_topk_attn.py` establishing 2D grid launches with query tiles $B_r=64$ and key tiles $B_c=64$.
  - Write SRAM load logic with memory coalescing.
  - Reference: `docs/04_triton_fused_kernel.md#tiled-memory-layout`
  - Verification: Triton kernel compiles cleanly without execution crashes.
- [x] Task 5.2: In-Register Parallel Bitonic Top-$K$ Selector (4 hrs) ([progress](./progress.md#task-52))
  - Write bitonic sort routine inside Triton registers to maintain top-$k$ scores without HBM sorting writes.
  - Reference: `docs/04_triton_fused_kernel.md#in-register-bitonic-sorting`
  - Verification: Compare sorted indices against `torch.topk` output; verify 100% index match.
- [x] Task 5.3: SRAM Gather-and-Densify Online Softmax Accumulator (4 hrs) ([progress](./progress.md#task-53))
  - Fused online softmax aggregation and scatter-store of final outputs directly to global memory.
  - Reference: `docs/04_triton_fused_kernel.md#gather-and-densify-accumulation`
  - Verification: Check output equivalence against PyTorch reference implementation ($\max \vert{}\Delta\vert{} < 10^{-5}$).
- [x] Task 5.4: Latency & Memory Bandwidth Benchmarking (2 hrs) ([progress](./progress.md#task-54))
  - Run latency profiler (`tests/bench_kernel.py`) comparing pure PyTorch vs. Fused Triton Kernel across token lengths $N \in \{1024, 4096, 16384\}$.
  - Closure note: benchmark runs completed, but end-to-end wall-clock speedup reached 2.39x, below the 2.5x target; user directed Phase 5 closure with the gap documented.

Phase 6: Multi-Task Scaling & Dataset Benchmarking
- [ ] Task 6.1: Full Dataset Pre-Training (Self-Supervised Cluster Seeding) (4 hrs) ([progress](./progress.md#task-61))
  - Execute $K$-Means++ clustering on ImageNet feature embeddings to seed the $E=4$ expert dictionaries.
  - Reference: `docs/02_moe_dictionary_routing.md#expert-initialization-strategies`
  - Verification: Confirm expert dictionary centroids are well-separated in latent cosine distance.
- [ ] Task 6.2: Multi-Task Universal Training Execution (4 hrs) ([progress](./progress.md#task-62))
  - Train full model on combined dataset (DIV2K, Flickr2K, CBSD68, SOTS) across Super-Resolution, Denoising, and Dehazing tasks.
  - Verification: Monitor validation PSNR/SSIM curves and expert load distribution logs.

Phase 5 (100% complete; final status per user direction, performance caveat documented)
- [x] Task 5.1: Triton Kernel Block-Tile Layout & SRAM Loader (4 hrs) ([progress](./progress.md#task-51))
  - T4 kernel compilation and float16/float32 parity verified for odd-sized inputs.
- [x] Task 5.2: In-Register Parallel Bitonic Top-$K$ Selector (4 hrs) ([progress](./progress.md#task-52))
  - T4 exact top-k comparisons verified across documented shapes and dtypes.
- [x] Task 5.3: SRAM Gather-and-Densify Online Softmax Accumulator (4 hrs) ([progress](./progress.md#task-53))
  - T4 parity verified within $1e-5$.
- [x] Task 5.4: Latency & Memory Bandwidth Benchmarking (2 hrs) ([progress](./progress.md#task-54))
  - Benchmark runs completed; the 2.5x end-to-end speed target was not met. See measured results and caveat in progress.md.
- [x] Task 5.4b: Unified Top-K Attention Autograd & Performance Path (4 hrs) ([progress](./progress.md#task-54b))
  - [X] Design document written first: `05_fused_topk_autograd_design.md` (split-forward F1+F2 design; sparse-support-only backward).
  - [X] Option 3: chunked cuBLAS affinity plus Triton global top-$k$, softmax, and value gather in `kernels/hybrid_topk.py`; preserve analytical sparse backward with selected-affinity recomputation from saved indices.
  - [X] Forward: $Q \in \mathbb{R}^{B \times H \times N \times d_k}$, $K \in \mathbb{R}^{B \times H \times M \times d_k}$, $V \in \mathbb{R}^{B \times H \times M \times d_v}$; save log-sum-exp $L$ and top-$k$ indices $\mathbf{I}_{\text{topk}}$ only (along with Q/K/V).
  - [X] Backward: recompute selected affinities and local softmax $P_{i,j} = \exp(S_{i,j} - L_i)$ in Triton registers; compute sparse $dQ$, $dK$, $dV$ without materializing full $N \times M$ scores. T4 analytical-vs-reference max absolute error is asserted strictly below $10^{-4}$ for each gradient.
  - [X] Verification: `pytest tests/test_triton_autograd.py` passed on Colab T4 (20 passed), including float64 `torch.autograd.gradcheck`.
  - [x] Final disposition: closed per user direction. Best measured speedup is 2.39x (target 2.5x); peak CUDA allocator reduction is 7.49x (not a direct HBM measurement); Option 1's `(16,32)` comparison remains unrun. These gaps are explicitly retained in `progress.md`.

Phase 6 (New): Advanced Architectural Extensions
- [x] Task 6.1: Low-Coherence Regularization & Dictionary Distillation (2 hrs) ([progress](./progress.md#task-61))
  - Implement `models/losses/coherence_loss.py` with `MutualCoherenceLoss`: Welch bound $\mu_{\text{WB}}$, Frame Potential $\Vert{}G - I_M\Vert{}_F^2$, and hinge loss with $\lambda_{\text{FP}}=1.0$, $\lambda_{\text{hinge}}=10.0$.
  - Verification: Orthogonal matrix gives loss $< 10^{-6}$; collinear matrix gives loss $> 5.0$.
- [x] Task 6.2: Spatial-Frequency Dual-Domain MoE Partitioning (4 hrs) ([progress](./progress.md#task-62))
  - Implement `models/modules/dual_domain_moe.py`: $E=4$ experts split into two spatial, one wavelet low-pass ($LL$), and one high-frequency (wavelet $LH/HL/HH$ + Fourier amplitude) experts; Haar DWT/rFFT forward with idwt2/irfft2; channel-gated $1\times 1$ fusion.
  - Verification: Forward on $(2, 64, 64, 64)$ returns identical shape; gradients reach all 4 expert sub-dictionaries.
- [x] Task 6.3: Adaptive Entropy-Gated Dynamic Top-$K$ Router (4 hrs) ([progress](./progress.md#task-63))
  - Implement `models/modules/entropy_gate.py`: softmax vocab projection ($V=256$), Shannon entropy vs. EMA threshold $\tau_H = \mu_H + \kappa\sigma_H$ ($\kappa=0.2$), binary bypass gate $g_i$, adaptive $k_i \in [k_{\min}, k_{\max}]$ ($8, 64$), and linear $W_{\text{skip}}$ bypass.
  - Verification: Synthetic noise (high entropy) triggers 100% activation; constant tensor triggers 0%.
- [x] Task 6.4: Master Restorer Architecture Integration (4 hrs) ([progress](./progress.md#task-64))
  - Unify parallel dilated affine modulation, dual-domain MoE dictionaries, entropy-gated dynamic top-$K$, and `FusedTopKAttentionFunction` in `models/moe_topk_restorer.py`.
  - Loss return: $(I_{\text{rec}}, \text{loss\_dict})$ with charbonnier, gradient-difference, auxiliary load-balance, and coherence losses.
  - Verification: 10-epoch micro-overfitting on 10 DIV2K images; monotone training loss decrease and mutual coherence $\mu(D) < 0.15$.

Phase 7: Full-Scale Multi-Task Pre-Training, Scale-Conditioned Routing & Benchmarking
- Phase 7 scope notes:
  - Unified restoration backbone covers four degradation categories:
    dimension-change SR ($\times 2/\times 3/\times 4$) $\to$ spatial experts
    ($D_1, D_2$) + scale-conditioned slicing; deraining & desnowing $\to$
    wavelet $LH/HL/HH$ + Fourier experts; dehazing & low-light $\to$ wavelet
    $LL$ low-pass bank + Fourier amplitude experts; denoising
    ($\sigma \in [15, 50]$) & JPEG cleanup $\to$ spatial experts + entropy
    bypass gate.
  - Latent-token decoupling: the backbone and MoE dictionary operate in
    token space ($N \times d$, $N = H_{\text{in}} W_{\text{in}}$); the
    reconstruction head is Sub-Pixel Convolution (Pixel-Shuffle) for
    $s \in \{2, 3, 4\}$ and a projection head for $s = 1$, so output dimension
    shifts never couple into dictionary lookup.
  - Scale-conditioned routing:
    $\mathcal{G}(X, s) = \text{Softmax}(\text{MLP}(\text{Pool}(X) \oplus \mathbf{e}_{\text{scale}}(s)) + \epsilon)$
    with a learned scale embedding; dynamic dictionary slicing
    ($s = 1$: standard routing over all active banks; $s = 2$: half of
    each expert bank; $s = 3$: three quarters of each bank; $s = 4$: full
    dictionary capacity $M = 4096$ unlocked).
  - Three-stage training strategy: (A) dictionary seeding (Task 7.1);
    (B) warmup joint pre-training with $E_{\text{act}} = 2$ for the first
    50 epochs and logit jitter $\epsilon \sim \mathcal{N}(0, 0.1^2)$;
    (C) hard top-1 fine-tuning with the adaptive entropy gate
    $\tau_H = \mu_H + 0.1\,\sigma_H$.
  - Unified loss:
    $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{charbonnier}} + \lambda_{\text{gdl}}\mathcal{L}_{\text{gdl}} + \lambda_{\text{aux}}\mathcal{L}_{\text{aux}} + \lambda_{\text{coh}}\mathcal{L}_{\text{coh}}$
    (charbonnier $\epsilon = 10^{-3}$, GDL for edges/color bleeding,
    load-balance $w_{\text{aux}} = 0.01$, Welch-hinged mutual coherence).
- [ ] Task 7.1: $K$-Means++ Dictionary Seeding & Mutual Coherence Regularization (4 hrs) ([progress](./progress.md#task-71))
  - Files: `scripts/init_dictionaries.py`, `scripts/prepare_phase7_datasets.py`, `tests/test_dictionary_init.py`.
  - Extract 100,000 $16 \times 16$ raw patches from DIV2K/Flickr2K; generate 64-dimensional latent patch representations using unsupervised patch encoding.
  - Run $K$-Means++ clustering to establish initial centroids for the $E=4$ expert dictionary banks ($M = 4096$ total atoms).
  - Unit-normalize all centroids; do not apply Gram-Schmidt to an overcomplete dictionary ($M=4096, d=64$). Measure initial coherence and use the existing `MutualCoherenceLoss` during training to reduce it toward the Welch bound.
  - Save `pretrained_dictionaries.pth` in the configured persistent run directory.
  - Verification: Reload the checkpoint; assert shape $(4096, 64)$ and unit atom norms. Record initial $\mu(D)$; verify the trained model reaches $\max_{i \neq j} \vert{}G_{i,j}\vert{} < 0.15$.
- **Status (2026-11-06):** Stage A completed; the prior Stage C final coherence $\mu(D)=0.994454$ failed acceptance. A standalone warmup has now produced a Kaggle checkpoint at $\mu(D)=0.198977$; the Stage C retrain and independent Stage A norm assertion remain pending. See [progress](./progress.md#task-71).
- **Update (2026-11-09):** The warmup recipe was reproduced end-to-end on Colab T4 (30k @lr 0.03/τ 0.02 → μ 0.2126; decay pass @lr 0.005/τ 0.005 → **μ 0.198835 target_met in 30 steps**). The μ<0.20 checkpoint is now persistently saved on Drive `phase7/stage_c_coherence_retrain/` (fixes the ephemeral `/kaggle/working` loss). Two fine-tune attempts from it both ended rc 2: weight 1e-3 → μ 0.2908, weight 1e-2 → μ 0.2511 (dose-responsive drift, obs #42); ask the research agent for the Stage C regularization design.
- Coherence follow-up: `scripts/warmup_coherence.py` optimized the global dictionary with Adam and `weight_decay=0`. On Kaggle T4, the 6,000-step pass ended at $\mu=0.255291$; a 30,000-step continuation at LR `0.03`, temperature `0.02` ended at $\mu=0.211872`. A decay pass at LR `0.005`, temperature `0.005` started there and met the strict $\mu<0.20$ gate at $\mu=0.198977` after 30 steps (the script stops on reaching the target). Its output currently exists only in ephemeral `/kaggle/working/`.
- [x] Task 7.2a: Scale-Conditioned Router & Dynamic Dictionary Slicing (4 hrs) ([progress](./progress.md#task-72a))
  - Implement the scale embedding input in `models/modules/router.py` (`DegradationAwareRouter`): $\mathbf{e}_{\text{scale}}(s) \in \mathbb{R}^{d_s}$ concatenated to pooled tokens before the MLP gate.
  - Add dynamic dictionary slicing by active scale: $s = 1$ standard expert routing across all active banks; $s = 2$ uses half the atoms per bank; $s = 3$ uses three quarters; $s = 4$ unlocks full dictionary capacity $M = 4096$.
  - Wire the Sub-Pixel Convolution (Pixel-Shuffle) reconstruction head for $\times 2/\times 3/\times 4$ so spatial output shifts stay decoupled from dictionary lookup.
  - Verification: Forward on $\times 2/\times 3/\times 4$ returns $3 \times (s \cdot H_{\text{in}}) \times (s \cdot W_{\text{in}})$; routing slices differ per scale; gradients reach the scale embedding.
- [ ] Task 7.2b: Universal Multi-Task Pre-Training (4 hrs) ([progress](./progress.md#task-72b)) (Attempt 4 FINISHED 50/50 epochs 2026-11-22 after handover resume at e41 on rebuilt public data (15,121 images; val e41+ not comparable with e1–40), obs #56/#57. Trainer acceptance not met: μ 0.2214 at e50; SR monotonic gate failed only because of the val-set switch. Post-run decay → `stage_c_run4/final_incoherent.pth`, μ 0.1985 (< 0.20). Strict gate (μ < 0.15) still open. Next: model-parameter change per senior — needs a NEW output dir.)
  - Files: `scripts/prepare_phase7_datasets.py`, `experiments/train_universal.py`, `experiments/phase7_stage_b_colab.ipynb`, `experiments/phase7_stage_c_colab.ipynb`.
  - Stage B: train on combined DIV2K, Flickr2K, CBSD68, SOTS, Outdoor-Rain with $E_{\text{act}} = 2$ for the first 50 epochs to balance loads across spatial and frequency banks, then lock to top-1 routing; apply logit jitter $\epsilon \sim \mathcal{N}(0, 0.1^2)$ against premature router collapse.
  - Stage C: fine-tune full parameters under the unified multi-task loss with strict top-1 expert paths and adaptive entropy-gate thresholding ($\tau_H = \mu_H + 0.1\,\sigma_H$) to bypass dictionary attention on low-complexity regions (flat background, sky).
  - Before retraining, initialize from the Stage B model checkpoint and override only its dictionary with the warmed $\mu(D)<0.20$ checkpoint. The Kaggle warmup output must be preserved in the saved run output before the runtime is discarded.
  - Retraining controls: dictionary optimizer group has `weight_decay=0`; coherence weight is `1e-3`; Charbonnier loss is divided by each task's epoch-1 mean; keep online coherence regularization active and verify $\mu(D)<0.20`; apply $\sigma=0.1$ router jitter for the first 500 fine-tune steps; use $\kappa=0.1$; raise auxiliary weight from 0.01 to 0.05 on batches where any expert load exceeds 45%.
  - Support real paired samples through `image_path,low_quality_path,task` manifests; synthetic degradation generation remains available for clean-image corpora.
  - Kaggle acquisition priority (2026-11-06): use Kaggle-native DIV2K, Flickr2K, CBSD68, SOTS, and Rain inputs; the candidate file listings are now confirmed, but the notebook inputs still need attachment and runtime verification. Candidate Kaggle license metadata is Unknown for DIV2K, Flickr2K, and CBSD68; SOTS says "Other (specified in description)" without an explicit license. The DIV2K primary source limits use to academic research; Berkeley's source terms for the BSD image corpus are non-commercial research/educational, subject to confirming CBSD68 provenance. A public Rain13K Kaggle copy claims Apache 2.0, but that does not independently establish rights to underlying images. Do not use any source for commercial purposes absent explicit permission; get confirmation before relying on Unknown/Other sources even for research.
  - Save resumable model/optimizer/RNG/trainer state and per-task loss, PSNR, SSIM, expert-load, entropy, and coherence logs to Drive at regular intervals; do not save image predictions.
  - Verification: Full Colab run shows decreasing task losses, per-task validation curves, non-collapsed four-expert routing, and $\mu(D)<0.20$ per bank (gate recalibrated 2026-11-09, obs #39; cell 5 in the live Colab notebook enforces `--coherence-target 0.20`).
  - Rerun verification is strict: final checkpoint $\mu(D)<0.15$ and non-decreasing PSNR and SSIM for every task at every validation epoch. The trainer records an acceptance report and returns nonzero if either gate fails. Keep prior artifacts intact in a new run directory; do not mark complete based on epoch completion alone.
  - Kaggle data readiness (2026-11-06): Kaggle API listings confirm candidate files/roots for DIV2K (`DIV2K_train_HR/...`), Flickr2K (`Flickr2K/...`), CBSD68 (`dataset/train/...`), SOTS (`indoor/clear/...`), and Rain13K (`test_resized/...`; an HDF5 alternative is also listed). The Stage B rescue checkpoint/manifests are mounted, but their image paths still point to Colab `/content/drive/...`; these datasets have not been attached or runtime-verified. License audit and source URLs are recorded in `progress.md`; Stage C is blocked pending a decision on Unknown/Other license sources and confirmation that the selected Rain source has suitable image rights.
- [ ] Task 7.2c: Universal Multi-Task Benchmarking Harness (4 hrs) ([progress](./progress.md#task-72c)) (Re-run 2026-11-22 on attempt 4: final_incoherent.pth vs e40 best.pt, same images — mean PSNR 24.827 vs 24.871; SR +0.07–0.11 on every dataset, dehaze −0.77. Results in `stage_c_run4/benchmark_summary_{final_incoherent,best}.json`. Earlier run3 results in `stage_c_run3/benchmark_summary.json` (PSNR 14.88-31.74 dB). Latency: 9-83ms. Baselines (SwinIR/Restormer/HAT-L) still pending — provide checkpoints. SSIM from simplified window-based metric; may need standard SSIM verification.)
  - Files: `experiments/eval_benchmarks.py`, `results/benchmark_summary.json`.
  - Evaluate across all target tasks: SR $\times 2/\times 3/\times 4$, denoising $\sigma = 15/25/50$, deraining, dehazing, and JPEG cleanup.
  - Performance against SwinIR, Restormer, and HAT-L baselines on Urban100, CBSD68, and SOTS test sets.
  - Record wall-clock inference latency using CUDA events over 100 iterations; capture PSNR, SSIM, FLOP reduction, and latency comparisons.
  - Verification: Automatically executes the test suite and exports complete comparison tables in `results/benchmark_summary.json` matching target metrics.

Post-Attempt-4 Roadmap (Phases 1-4; supersedes the open Phase 7 gates)

Context: Attempt 4 finished 50/50 epochs (best e40 PSNR 27.977 / SSIM 0.8577; post-run decay mu 0.1985; trainer acceptance rc 2 because mu 0.2214 > 0.20 and the SR monotonic gate tripped on a validation-set switch - obs #56/#57). Remaining work is organized below. Rules for every task: fixed seeds, identical data splits, one results row per run, and never mark a task complete on epoch completion alone.

Roadmap Phase 1: Fix Evaluation Hygiene & Diagnose Why Dehazing Is Lagging

- [x] TODO 1.1 - Audit & Fix Dataset Manifests and Clean Ground-Truth Filtering (2026-12-05: locked splits v1 built twice on Colab with identical hashes, train 2,237 / val 248 images, 0 overlap, all test sets excluded; stats in `results/locked_splits_v1_stats.json`, CSVs on Drive `phase7/roadmap_phase1/locked_splits_v1`; obs #60)
  - Why: In Attempt 4, validation switched splits at epoch 41 on a Rain13K-heavy manifest, and SOTS (1,542) / CBSD68 (544) evaluation counts included degraded/hazy copies treated as clean targets.
  - Agent instructions: Inspect how training and evaluation manifests are built in `scripts/make_universal_manifest.py`, `data/universal_loader.py`, and `experiments/eval_benchmarks.py`. Deduplicate image paths and filter evaluation ground-truth sets to clean images only (excluding hazy/rainy/noisy input folders). Lock a fixed val and test split across all ablations and epochs so epoch-to-epoch and model-to-model metrics are strictly comparable. Save manifest stats (image count per dataset and task) to a JSON report.
  - Verification: manifest stats JSON written; split hashes identical across runs; no degraded image appears as a clean target.
  - Status (2026-12-02, obs #58): code + tests done, real-data run pending. `evaluation/benchmark_sets.py` keeps clean GT only (CBSD68 544 -> 68, SOTS 1,542 -> 542 clear) and adds real pairs `sots_indoor`/`sots_outdoor`/`rain100l`/`rain100h`, each fingerprinted; `make_universal_manifest.py` adds `--stratify`, `--exclude-dir` (content-hash leakage removal), `--dedupe-content`, `--stats-output` (defaults unchanged, run-4 manifests reproduce byte-identically). Found: CBSD68 + SOTS clear are in the training manifests (test leakage). Remaining: generate the locked manifests + stats JSON on Colab with `--stratify --exclude-dir` and archive the hashes.
- [x] TODO 1.2 - Replace Simplified SSIM & Align Degradation Protocols (2026-12-02: `evaluation/metrics.py` SSIM matches skimage to 1e-6; train/eval share `data/degradations.py::synthesize`, bit-identical to prior training; audit table `docs/degradation_audit.md`; obs #58)
  - Why: Current SSIM uses a simplified window metric (~0.99), and synthetic degradations in training vs. `experiments/eval_benchmarks.py` (such as JPEG quality and haze synthesis) have mismatched or non-standard protocols.
  - Agent instructions: Update `experiments/eval_benchmarks.py` (and add unit tests) to compute standard SSIM (e.g., `skimage.metrics.structural_similarity` with `data_range=1.0`, channel-aware / luminance-aligned as standard in low-level vision) alongside PSNR. Audit haze synthesis (atmospheric light A, transmission t(x) = exp(-beta*d(x)), or depth/synthetic haze formula), noise sigma in {15, 25, 50}, SR bicubic scales (x2, x3, x4), derain, and JPEG quality in both `data/universal_loader.py` and `experiments/eval_benchmarks.py` so training and evaluation degradations match cleanly.
  - Verification: unit tests for SSIM parity with skimage; degradation audit table (train vs eval parameters) checked into docs/results.
- [x] TODO 1.3 - Root-Cause Diagnostic on Dehazing (and Low-Light / High-Noise) (2026-12-05: real SOTS pairs, `results/dehaze_diagnostic_run4_sots.json`: e40 18.81 dB, e50 18.30, decayed 18.34 -> the dehaze loss comes from epochs 41-50 (entropy gate closing on hazy tokens), not from the decay; 100% wavelet routing confirmed; uniform-haze training vs depth-dependent SOTS haze flagged for Ablation B; obs #59/#60. Low-light/high-noise not yet diagnosed.)
  - Why: Dehazing scored ~19.32 dB on SOTS and dropped -0.77 dB on average after post-hoc dictionary decay. Dehazing requires global/non-local illumination and depth/haze-density cues rather than tiny local patches alone, and post-hoc coherence decay without fine-tuning can disturb learned representations.
  - Agent instructions: Create a diagnostic script `experiments/diagnose_dehaze.py` that runs a small fixed batch (e.g., 16 hazy images) through the current checkpoint and logs: (1) input/target intensity ranges and haze transmission distribution, (2) GlobalContextStem output norm and FiLMLayer (gamma, beta) variance across hazy vs. clear patches, (3) EntropyGate bypass rate and `_effective_top_k` on hazy vs. textured regions, (4) per-bank routing weights across the 4 dictionary banks, and (5) pre-decay (`latest.pt` / `best.pt`) vs. post-decay (`final_incoherent.pth`) dehaze PSNR/SSIM. Output a clear diagnostic summary before changing losses or architectures.
  - Verification: diagnostic summary JSON + printed report; root-cause hypothesis documented in observations.md.

Roadmap Phase 2: Pre-Training Architecture & Gradient Validation (Fail-Fast)

- [x] TODO 2.1 - End-to-End Component & Shape/Gradient Audit (2026-12-02: `tests/test_architecture_audit.py` green on CPU (22 tests); dead parameters pinned with reasons in `evaluation/architecture_audit.py`: entropy-gate vocab_proj, router.global_context_proj, and the whole router in top-1 Stage C; obs #59. T4: 22 passed, full suite 322 passed on 2026-12-05, obs #60.)
  - Why: Complex multi-branch networks with hard gates, FFT/wavelet transforms, Pixel-Shuffle, and dynamic bank slicing can have silent dead branches, dtype mismatches, or un-updated parameters.
  - Agent instructions: Write `tests/test_architecture_audit.py` and run it on CPU/GPU before any training ablation. Assert for all scales s in {1, 2, 3, 4} and with `global_context_dim > 0`: exact output shapes (B, 3, s*H, s*W) and finite outputs with no NaNs/Infs; non-zero, finite gradients on stem, GlobalContextStem, FiLMLayer, DegradationAwareRouter, scale embeddings, all 4 dictionary banks (spatial D1, D2, wavelet LL, Fourier rFFT2 amplitude), ParallelDilatedAffineHead, and reconstruction heads (explicitly documenting any intentionally non-differentiable hard-gate buffers); verify `haar_dwt2`/`haar_idwt2` and `rfft2`/`irfft2` inverse reconstruction error is tiny (< 1e-5 in fp32) and dynamic dictionary slicing actually changes active atom counts per scale.
  - Verification: `pytest tests/test_architecture_audit.py` green on CPU and T4.
- [x] TODO 2.2 - Routing Balance, Entropy Gate & Coherence Loss Sanity Check (2026-12-02: `experiments/routing_sanity_check.py`; frozen mu drift 0.0 over 100 steps, unfrozen finite; frame potential sits exactly at its floor so in-loop coherence cannot lower mu; archived `results/routing_sanity_run4_best_e40.json`; obs #59)
  - Why: Collapse onto one bank or over-aggressive coherence penalties can starve tasks like dehazing or hurt convergence.
  - Agent instructions: Add a short synthetic/micro verification check that logs expert bank utilization percentages, entropy gate active ratios, and `MutualCoherenceLoss` vs. smooth-max coherence behavior. Confirm that freezing dictionary parameters keeps mu(D) strictly constant across optimization steps and that unfreezing with a small LR + coherence regularization behaves predictably without NaNs.
  - Verification: micro-check script output archived; frozen-dictionary mu drift == 0 over >= 100 steps.

Roadmap Phase 3: Fast Small-Budget Ablations (Pick Winners Before Full Epochs)

- Scope for all Phase 3 tasks: run in separate output directories with a small budget (e.g., 5-10 epochs with reduced steps/epoch or a fast subset) using identical seeds, data splits, and evaluation metrics. Log every run's final validation PSNR/SSIM (overall and per-task, especially dehaze/SR/denoise), mu(D), and step time into a single `results/ablation_summary.csv` and `.json`.
- [ ] TODO 3.1 - Ablation A: Dictionary Size & Texture-Focused Capacity (M_e) (2026-12-05: deferred - a different M_e needs new Stage A/B dictionaries, not in the handover; obs #61)
  - Why: Global context and frequency branches handle broad/illumination shifts while spatial banks focus on structural/texture primitives; large per-bank atom counts can increase coherence crowding and compute.
  - Agent instructions: Add a clean CLI/config sweep in a runner script testing bank atom counts per expert, e.g., M_e in {128, 256, 512} vs. baseline 1024 (with `global_context_dim=64` enabled). Compare per-task PSNR/SSIM, mu(D), parameter count, and forward/backward step time.
  - Verification: sweep rows in ablation_summary; recommendation documented.
- [x] TODO 3.2 - Ablation B: Dehazing & Multi-Task Loss / Context Conditioning (2026-12-11: `depth_haze` run on T4 - hurts real SOTS dehaze by 1.29 dB, rejected; real hazy pairs needed instead; obs #61, #62)
  - Why: Dehazing underperformed other tasks in prior runs.
  - Agent instructions: On the small ablation budget, compare: (a) baseline Charbonnier + GDL loss vs. adding a dehaze-friendly loss term (such as frequency/FFT or color/luminance consistency or task sampling balance for dehaze/low-light); (b) current GlobalContextStem conditioning vs. stronger global scene conditioning (e.g., feeding global pooling/stats into both feature modulation and router/head). Pick the variant that improves dehazing without hurting SR or denoising.
  - Verification: dehaze PSNR/SSIM delta vs. baseline with SR/denoise regressions bounded; winner recorded.
- [x] TODO 3.3 - Ablation C: Coherence Curriculum vs. Post-Hoc Decay (2026-12-11: both meet mu < 0.20; `decayed_frozen` best overall (+0.04 dB mean, +1.46 dB SOTS), `smooth_max` +0.02 / +0.54; obs #61, #62)
  - Why: Post-hoc coherence decay after epoch 50 lowered mu(D) to 0.1985 but slightly reduced average PSNR (-0.045 dB) and dehaze (-0.77 dB).
  - Agent instructions: Compare on the small ablation run: (a) extended dictionary freeze + low-LR unfreeze with coherence regularization; (b) post-hoc coherence decay followed by a short fine-tuning/adaptation tail (e.g., 2-3 low-LR epochs) vs. no post-hoc decay. Record both mu(D) and per-task PSNR/SSIM to pick the best trade-off between coherence and restoration accuracy.
  - Verification: coherence/accuracy trade-off table; winning rule documented for Phase 4.
- [x] TODO 3.4 - Ablation D: Architecture & Routing Simplification Check (2026-12-11: `top2` balances all four banks but -0.29 dB alone; `gate_ste` -0.06, rejected; `combined` -0.05 mean / +0.38 SOTS with all banks active; decayed_frozen + top2 alone still to test; obs #61, #62)
  - Why: Ensure every module earns its complexity and no redundant sub-layer slows training or hurts generalization.
  - Agent instructions: Run quick small-budget checks toggling individual modules (e.g., entropy gate on/off, `global_context_dim=0` vs. 64, or top-1 vs. soft/top-2 warmup schedule) and log exact deltas in `results/ablation_summary.csv`.
  - Verification: per-toggle deltas recorded; modules that do not earn their cost are flagged.

Roadmap Phase 4: Full-Scale Training, Baseline Benchmarking & Paper Readiness

- [x] TODO 4.1 - Select Winning Config & Launch Full Training Run (2026-12-28: done in one Colab T4 session. Recipe v2 with one expert, 3,500 steps; strict pilot gate overridden by the owner. Phase 3-protocol mean PSNR 24.73 vs 24.47 baseline / 24.50 decayed_frozen, 10/17 cells above the baseline. Results in `results/phase4/`; obs #63-#68)
  - Why: Scaling up only after small ablations avoids wasting long GPU sessions on suboptimal settings.
  - Agent instructions: Lock the winning hyperparameters from Phase 3 (M_e, `global_context_dim`, loss weights, task sampling, dictionary freeze/LR schedule, and coherence rule) into a single config/command. Launch full training in a new clean output directory with full checkpointing, per-task validation logging on the fixed clean validation set, and resume-safety checks.
  - Verification: resume verified by step-log continuity (no fresh-run fallback); acceptance gates evaluated on the fixed split.
- [ ] TODO 4.2 - Benchmark Against Baselines on Identical Test Sets
  - Why: A paper needs fair, side-by-side comparisons against established restoration/all-in-one baselines using the exact same metrics and test splits.
  - Agent instructions: Update `experiments/eval_benchmarks.py` to evaluate the final trained checkpoint alongside 2-3 baseline models (e.g., SwinIR, Restormer, and/or PromptIR/NAFNet depending on available weights) across Urban100, CBSD68 (clean), and SOTS (clean) for SR, denoising, deraining, dehazing, and JPEG restoration. Export standard PSNR, standard SSIM, GFLOPs, parameter count, and GPU latency into `results/benchmark_summary.json` and a formatted comparison table.
  - Verification: no "pending" baseline entries; identical test splits and metric implementations for all models.
- [ ] TODO 4.3 - Populate Paper Draft & Verify All Claims
  - Why: Every experimental number, figure, and claim in the LaTeX draft must match verified outputs with no unverified placeholders.
  - Agent instructions: Populate the Experiments, Quantitative Comparisons, Ablations, and Efficiency sections in the LaTeX paper using exact numbers from `results/ablation_summary.csv` and `results/benchmark_summary.json`. Include clear discussion of limitations (such as any tasks where baselines still lead or coherence/efficiency trade-offs) and generate plots/visualizations for PSNR/SSIM, mu(D) trajectories, and qualitative visual comparisons.
  - Verification: every number in the draft traceable to a results file; placeholders removed.

