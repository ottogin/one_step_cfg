# One-Step CFG via Constrained Denoising

Train a single diffusion denoiser so that sampling takes **one network evaluation per step** (no classifier-free guidance, no external teacher), with the guidance scale determined automatically by variance matching.

## Method & Math

### 1. Constrained Denoising Problem
Let $D^*_c(x_t, c) = \mathbb{E}[x_0 \mid x_t, c]$ and $D^*(x_t) = \mathbb{E}[x_0 \mid x_t]$ be the Bayes-optimal conditional and unconditional MMSE denoisers. Solve:

$$\min_{D} \; \mathbb{E}\!\left[\|D(x_t, c) - x_0\|_2^2\right]$$

subject to:
1. **Conditional consistency (C1):** $\mathbb{E}_{c \mid x_t}[D(x_t, c)] = D^*(x_t)$
2. **Total variance preservation (C2):** $\operatorname{Var}(D(x_t, c)) = \operatorname{Var}(x_0)$

The unique $L^2$ minimizer is classifier-free guidance at the Variance-Matched Guidance (VMG) scale:

$$D^{\text{opt}}(x_t, c) = D^*(x_t) + \alpha\big(D^*_c(x_t, c) - D^*(x_t)\big), \qquad \alpha = \sqrt{\frac{\mathbb{E}\|x_0 - D^*(x_t)\|_2^2}{\mathbb{E}\|D^*_c(x_t, c) - D^*(x_t)\|_2^2}} \ge 1.$$

### 2. Clean Lagrangian Loss (Eliminating C1 in Closed Form)
Forming the Lagrangian with function-valued multiplier $\lambda(x_t)$ for C1 and scalar multiplier $\mu$ for C2, stationarity gives $\lambda(x_t) = \mu(\mathbb{E}[x_0] - D^*(x_t))$. Substituting back eliminates $\lambda(x_t)$ completely:

$$\mathcal{L}(D) = \mathbb{E}\!\left[\|D(x_t, c) - x_0\|_2^2 + \mu\,\|D(x_t, c) - \operatorname{sg}[D_{\text{ema}}(x_t, \emptyset)]\|_2^2\right], \qquad \mu = \frac{1}{\alpha} - 1 \le 0.$$

- Uses standard label dropout (`0.1`–`0.2`): dropped-label samples set $\mu = 0$ and train $D(x_t, \emptyset) \to D^*(x_t)$ by plain MSE.
- Conditional samples have exact population minimizer $D_u + \alpha(D^*_c - D_u)$.
- **Zero extra heads or parameters:** identical architecture to stock EDM2. Sampling calls $D(x_t, c)$ once per step.
- Learned EDM2 `logvar` is fit on unconditional samples only so guidance does not inflate uncertainty weights.

### 3. Setting $\alpha$ Automatically via C2
We implement two single-scalar (global) C2 rules with no hand-tuned $w$ and no per-noise-level bins:

- **Scale-invariant closed form (`--cl=c2_cos`, recommended):** Since $D - D_u \propto D^*_c - D_u$ and $x_0 - D^*_c \perp (D - D_u)$, any network lag factor cancels identically:
  $$\alpha = \frac{\|x_0 - D_u\|_{L^2}\,\|D - D_u\|_{L^2}}{\langle D - D_u,\; x_0 - D_u \rangle_{L^2}} = \frac{1}{\cos\theta(D - D_u,\; x_0 - D_u)}.$$
- **Windowed variance matching (`--cl=c2_global`):** Accumulates unbiased $(\operatorname{Var}(D_u), \operatorname{Cov}(D_u, g), \operatorname{Var}(g))$ over a fresh step window ($g = D - D_u$) and solves $\operatorname{Var}(D_u + k g) = \operatorname{Var}(x_0)$ for a damped update $\alpha \leftarrow \alpha k^\eta$.
- **Fixed scale (`--cl=fixed`):** Holds $\alpha = w$ constant.

---

## ImageNet-64 Results (EDM2-XS)

Evaluated on 10k samples, 32-step Heun ODE. Primary metrics: DINOv2 precision ($P_{\text{DINOv2}}$) with recall ($R_{\text{DINOv2}}$) as collapse guard, plus $\text{FD}_{\text{DINOv2}}$ and FID. `DA` is a 134M-image label-dropout EDM2-XS baseline; `fw_ctrl` adds 16M normal-loss images at $0.25\times$ LR.

| Model | Calls/step | $P_{\text{DINOv2}} \uparrow$ | $R_{\text{DINOv2}} \uparrow$ | $\text{FD}_{\text{DINOv2}} \downarrow$ | $\text{FID} \downarrow$ |
|---|---:|---:|---:|---:|---:|
| **Baselines (2 calls/step)** | | | | | |
| `DA`, unguided | 1 | 0.625 | 0.621 | 299.1 | 7.9 |
| `DA`, CFG $w=4.05$ (134M) | 2 | 0.900 | 0.260 | 164.4 | 31.6 |
| `DA`, VMG schedule (134M) | 2 | 0.911 | 0.170 | 194.6 | 37.6 |
| `fw_ctrl`, CFG $w=4.05$ (134M + 16M) | 2 | 0.908 | 0.364 | 132.9 | 26.8 |
| Guidance distillation $w=4.05$ (16M, frozen `DA`) | 1 | 0.883 | 0.290 | 167.0 | 30.4 |
| **Clean Lagrangian — Fine-tune from `DA` (16M)** | | | | | |
| Fixed $w=4.05$ (`--cl=fixed`) | 1 | 0.906 | **0.350** | **136.8** | **27.4** |
| Auto Global-C2 (`--cl=c2_global`, $\alpha_0 = 1$) | 1 | **0.912** | 0.271 | 163.9 | 32.4 |
| **Clean Lagrangian — From scratch (134M, 1 run)** | | | | | |
| Fixed $w=4.05$ (`--cl=fixed`, EMA $D_u$, 16M ramp) | 1 | **0.917** | 0.201 | 183.6 | 35.2 |
| Auto Global-C2 (`--cl=c2_global`, feedback) | 1 | 0.895 | 0.122 | 242.1 | 38.7 |

![Same-noise comparison on ImageNet-64](assets/compare_ft.png)

*Note:* From-scratch `c2_global` overshot ($\alpha \to 6.87$) due to lag compensation in feedback variance matching; `c2_cos` eliminates this feedback loop (measuring $\alpha \approx 4.3\text{–}4.6$ even on the over-guided checkpoint) and is the active next run.

---

## Usage

**Fine-tune from a pretrained EDM2 checkpoint (16M images, automatic $\alpha$):**
```bash
torchrun --standalone --nproc_per_node=8 edm2/train_edm2.py \
  --outdir=runs/ft_cos --data=/path/to/img64.zip --preset=edm2-img64-xs \
  --duration=16Mi --batch-gpu=256 --snapshot=4Mi \
  --init-from=/path/to/training-state.pt --lr-offset=134217728 --lr-mult=0.25 \
  --cl=c2_cos --cl-ramp=1Mi --cl-win-steps=32 --cl-settle-steps=8
```

**Single-run from scratch (134M images, 96M plain warmup $\to$ 38M guided):**
```bash
torchrun --standalone --nproc_per_node=8 edm2/train_edm2.py \
  --outdir=runs/scratch_cos --data=/path/to/img64.zip --preset=edm2-img64-xs \
  --duration=128Mi --batch-gpu=256 --snapshot=8Mi \
  --cl=c2_cos --cl-label-dropout=0.2 --cl-warmup=96Mi --cl-ramp=4Mi
```

**Evaluate (1-call single net vs 2-call CFG) & per-$\sigma$ diagnostic:**
```bash
python eval/sweep.py --entries entries.txt --task 0 --ntasks 1 --out eval_out --real real_feats.npz
python eval/diag.py --ref da.pkl --data /path/to/img64.zip --ckpt ours=snapshot.pkl
```

## Layout
- `edm2/`: Stock EDM2 + `CleanLagrangeLoss` in `edm2/training/training_loop.py` and CLI flags in `edm2/train_edm2.py`.
- `eval/`: `sweep.py` (FID, $\text{FD}_{\text{DINOv2}}$, precision/recall), `diag.py` (per-$\sigma$ $\alpha_{\text{eff}}$, $D_u$ MSE, variance ratio, $1/\cos\theta$).
- `scripts/`: Slurm 8-GPU training wrapper (`train.sbatch`).
- `toy2d/`: 2D Gaussian mixture experiments verifying C1/C2 closed-form vs Lagrangian training.
