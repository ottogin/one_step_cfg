# One-Step CFG

Bake Classifier-Free Guidance (CFG) directly into a single diffusion model using a constrained denoising loss. At inference, sampling uses **one network evaluation per step** with the exact same architecture—no second unconditional pass, no external teacher, and optional automatic guidance-scale selection.

![Same-noise comparison on ImageNet-64](assets/comparison.png)

*Same initial noise and class across every column (EDM2-XS, ImageNet-64, 32-step Heun ODE). Our single-call models match two-call CFG at half the inference cost.*

---

## Method

Standard denoising score matching minimizes $\mathbb{E}[\|D(x_{t}, c) - x_{0}\|_{2}^{2}]$, recovering the conditional MMSE denoiser $D_{c}^{\ast}(x_{t}, c) = \mathbb{E}[x_{0} \mid x_{t}, c]$. Because the conditional expectation averages over plausible images, $\mathrm{Var}(D_{c}^{\ast}) < \mathrm{Var}(x_{0})$.

### 1. Guidance as Constrained Denoising

Add two constraints to standard denoising:

$$
\min_{D} \; \mathbb{E}\!\left[\|D(x_{t}, c) - x_{0}\|_{2}^{2}\right]
$$

subject to:

1. **Conditional consistency (C1):** $\mathbb{E}_{c \mid x_{t}}[D(x_{t}, c)] = D^{\ast}(x_{t})$
2. **Variance preservation (C2):** $\mathrm{Var}(D(x_{t}, c)) = \mathrm{Var}(x_{0})$

where $D^{\ast}(x_{t}) = \mathbb{E}[x_{0} \mid x_{t}]$ is the unconditional denoiser. The unique $L^{2}$ solution is CFG at the Variance-Matched Guidance (VMG) scale:

$$
D^{\mathrm{opt}}(x_{t}, c) = D^{\ast}(x_{t}) + \alpha\bigl(D_{c}^{\ast}(x_{t}, c) - D^{\ast}(x_{t})\bigr), \qquad \alpha = \sqrt{\frac{\mathbb{E}\|x_{0} - D^{\ast}(x_{t})\|_{2}^{2}}{\mathbb{E}\|D_{c}^{\ast}(x_{t}, c) - D^{\ast}(x_{t})\|_{2}^{2}}} \ge 1.
$$

### 2. Single-Network Training Loss

Writing the Lagrangian with multiplier $\lambda(x_{t})$ for C1 and scalar multiplier $\mu$ for C2, stationarity gives $\lambda(x_{t}) = \mu(\mathbb{E}[x_{0}] - D^{\ast}(x_{t}))$. Substituting $\lambda(x_{t})$ back eliminates it completely and leaves a single regression-style loss:

$$
\mathcal{L}(D) = \mathbb{E}\!\left[\|D(x_{t}, c) - x_{0}\|_{2}^{2} + \mu\,\|D(x_{t}, c) - \mathrm{sg}[D_{\mathrm{ema}}(x_{t}, \emptyset)]\|_{2}^{2}\right], \qquad \mu = \frac{1}{\alpha} - 1 \le 0.
$$

- **One network, no extra heads:** Standard label dropout (`0.1`–`0.2`) trains $D(x_{t}, \emptyset) \to D^{\ast}(x_{t})$ with $\mu = 0$; conditional samples use $\mu = 1/\alpha - 1$ and converge to $D^{\ast} + \alpha(D_{c}^{\ast} - D^{\ast})$.
- **Sampling:** Call $D(x_{t}, c)$ once per ODE step—identical cost to unguided diffusion.
- **Choosing $\alpha$:** Either set $\alpha = w$ directly (`--cl=fixed`), or let C2 determine $\alpha$ automatically during training with no hand-tuned scale:
  - **Scale-invariant closed form (`--cl=c2_cos`):** Since $D - D_{u} \propto D_{c}^{\ast} - D_{u}$ and $x_{0} - D_{c}^{\ast} \perp (D - D_{u})$,
    $$
    \alpha = \frac{\|x_{0} - D_{u}\|_{L^{2}}\,\|D - D_{u}\|_{L^{2}}}{\langle D - D_{u},\; x_{0} - D_{u}\rangle_{L^{2}}}.
    $$
  - **Windowed variance matching (`--cl=c2_global`):** Solves $\mathrm{Var}(D_{u} + k(D - D_{u})) = \mathrm{Var}(x_{0})$ over fresh step windows to update $\alpha$.

---

## Results (ImageNet-64, EDM2-XS)

10k samples, 32-step Heun ODE. Evaluated with DINOv2 precision ($P_{\mathrm{DINOv2}}$), recall ($R_{\mathrm{DINOv2}}$), $\mathrm{FD}_{\mathrm{DINOv2}}$, and FID. `DA` is a 134M-image label-dropout baseline; `DA + 16M` continues training for 16M images at $0.25\times$ LR (matched compute for fine-tuning).

| Method | Calls/step | $P_{\mathrm{DINOv2}} \uparrow$ | $R_{\mathrm{DINOv2}} \uparrow$ | $\mathrm{FD}_{\mathrm{DINOv2}} \downarrow$ | $\mathrm{FID} \downarrow$ |
|---|---:|---:|---:|---:|---:|
| Unguided (`DA + 16M`) | 1 | 0.619 | 0.623 | 401.8 | 11.4 |
| CFG $w=2.0$ (`DA + 16M`) | 2 | 0.781 | 0.600 | 150.4 | 8.7 |
| CFG $w=3.0$ (`DA + 16M`) | 2 | 0.872 | 0.455 | 122.6 | 19.7 |
| CFG $w=4.05$ (`DA + 16M`) | 2 | 0.908 | 0.364 | 132.9 | 26.8 |
| CFG $w=4.05$ (`DA`, 134M) | 2 | 0.900 | 0.260 | 164.4 | 31.6 |
| CFG VMG schedule (`DA`, 134M) | 2 | 0.911 | 0.170 | 194.6 | 37.6 |
| Guidance distillation $w=4.05$ (16M) | 1 | 0.883 | 0.290 | 167.0 | 30.4 |
| **Ours — fine-tune, fixed $w=4.05$ (16M)** | **1** | **0.906** | **0.350** | **136.8** | **27.4** |
| **Ours — fine-tune, auto C2 (16M)** | **1** | **0.912** | **0.271** | **163.9** | **32.4** |
| **Ours — from scratch, fixed $w=4.05$ (134M)** | **1** | **0.917** | **0.201** | **183.6** | **35.2** |

---

## Usage

**Fine-tune from a pretrained EDM2 checkpoint (16M images):**

```bash
torchrun --standalone --nproc_per_node=8 edm2/train_edm2.py \
  --outdir=runs/ft_c2 --data=/path/to/img64.zip --preset=edm2-img64-xs \
  --duration=16Mi --batch-gpu=256 --snapshot=4Mi \
  --init-from=/path/to/training-state.pt --lr-offset=134217728 --lr-mult=0.25 \
  --cl=c2_cos --cl-ramp=1Mi --cl-win-steps=32 --cl-settle-steps=8
```

**Train from scratch in a single run (134M images):**

```bash
torchrun --standalone --nproc_per_node=8 edm2/train_edm2.py \
  --outdir=runs/scratch_c2 --data=/path/to/img64.zip --preset=edm2-img64-xs \
  --duration=128Mi --batch-gpu=256 --snapshot=8Mi \
  --cl=c2_cos --cl-label-dropout=0.2 --cl-warmup=96Mi --cl-ramp=4Mi
```

Use `--cl=fixed --cl-w=4.05` to train for any chosen fixed guidance scale $w$.

**Evaluate & run per-$\sigma$ diagnostics:**

```bash
python eval/sweep.py --entries entries.txt --task 0 --ntasks 1 --out eval_out --real real_feats.npz
python eval/diag.py --ref da.pkl --data /path/to/img64.zip --ckpt ours=snapshot.pkl
```

## Repository Layout

- `edm2/` — Stock EDM2 + `CleanLagrangeLoss` (`edm2/training/training_loop.py`, `edm2/train_edm2.py`).
- `eval/` — `sweep.py` (FID, $\mathrm{FD}_{\mathrm{DINOv2}}$, precision/recall) and `diag.py` (per-$\sigma$ diagnostics).
- `scripts/` — Slurm 8-GPU training wrapper (`train.sbatch`).
- `toy2d/` — 2D Gaussian mixture verification (`toy2d.py`).
