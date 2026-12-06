"""2D toy experiments for the constrained-denoiser problem.

Options (per noise level sigma):
  1  no constraints                 -> D*_c
  2  C1 only                        -> D*_c (C1 holds automatically)
  3  C2 only (total variance)       -> m + beta (D*_c - m)
  4  C1 + C2 (total variance)       -> D* + alpha (D*_c - D*)
  5  C1 + C2 (full covariance)      -> D* + T (D*_c - D*)

Methods:
  A  closed form with exact GMM denoisers
  B  train cond + uncond nets by MSE, then apply the closed-form maps
  C  train one net per option from scratch with Lagrange multipliers
     (function-valued multiplier lambda(x_t, sigma) for C1, per-level scalar mu or
      2x2 matrix M for C2)

Noise: VE / EDM, x_t = x_0 + sigma * eps. Sampler: EDM Heun ODE.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float32)
DEV = torch.device(os.environ.get("DEV", "cpu"))
SMIN, SMAX = 0.005, 20.0
OPTS = [1, 2, 3, 4, 5]


# ----------------------------------------------------------------------------- data
class GMM:
    """Class-labelled isotropic Gaussian mixture. A component belongs to one class."""

    def __init__(self, name, means, stds, labels, weights=None):
        self.name = name
        self.mu = torch.tensor(means, dtype=torch.float64)
        self.s2 = torch.tensor(stds, dtype=torch.float64) ** 2
        k = len(means)
        w = torch.ones(k, dtype=torch.float64) if weights is None else torch.tensor(weights, dtype=torch.float64)
        self.w = w / w.sum()
        self.lab = torch.tensor(labels)
        self.C = int(self.lab.max()) + 1
        self.pc = torch.zeros(self.C, dtype=torch.float64).index_add_(0, self.lab, self.w)
        self.m = (self.w[:, None] * self.mu).sum(0)
        S = (self.w[:, None, None] * (self.s2[:, None, None] * torch.eye(2, dtype=torch.float64)
                                      + self.mu[:, :, None] * self.mu[:, None, :])).sum(0)
        self.S0 = S - torch.outer(self.m, self.m)
        self.V0 = float(torch.trace(self.S0))
        self.sd = math.sqrt(self.V0 / 2)  # sigma_data for preconditioning

    def sample(self, n, c=None, gen=None):
        w = self.w.clone()
        if c is not None:
            w = w * (self.lab == c)
        k = torch.multinomial(w, n, replacement=True, generator=gen)
        x = self.mu[k] + self.s2[k].sqrt()[:, None] * torch.randn(n, 2, dtype=torch.float64, generator=gen)
        return x, self.lab[k]

    def _post(self, x, sigma, c=None):
        """x (n,2) float64, sigma scalar or (n,1). Returns log-resp (n,K), per-comp means (n,K,2)."""
        x = x.double()
        sig2 = sigma ** 2 if not torch.is_tensor(sigma) else sigma.double() ** 2
        v = self.s2[None, :] + sig2  # (n,K)
        d = x[:, None, :] - self.mu[None]
        logp = self.w.log()[None] - (d ** 2).sum(-1) / (2 * v) - torch.log(2 * math.pi * v)
        if c is not None:
            logp = logp.masked_fill(self.lab[None, :] != c[:, None], -float("inf"))
        mk = self.mu[None] + (self.s2[None, :] / v)[..., None] * d
        return logp, mk

    def denoise(self, x, sigma, c=None):
        logp, mk = self._post(x, sigma, c)
        r = torch.softmax(logp, 1)
        return (r[..., None] * mk).sum(1)

    def class_post(self, x, sigma):
        logp, _ = self._post(x, sigma)
        r = torch.softmax(logp, 1)
        return torch.zeros(x.shape[0], self.C, dtype=torch.float64).index_add_(1, self.lab, r)

    def logpdf_class(self, x, c):
        logp, _ = self._post(x, 0.0, c)
        return torch.logsumexp(logp, 1) - self.pc[c].log()


def make_datasets():
    ds = {}
    ang = np.arange(8) * 2 * np.pi / 8
    ds["ring8"] = GMM("ring8", np.stack([1.5 * np.cos(ang), 1.5 * np.sin(ang)], 1).tolist(),
                      [0.15] * 8, [k % 2 for k in range(8)])
    t = np.linspace(0, np.pi, 20)
    outer = np.stack([np.cos(t), np.sin(t)], 1)
    inner = np.stack([1 - np.cos(t), 0.5 - np.sin(t)], 1)
    pts = (np.concatenate([outer, inner]) - np.array([0.5, 0.25])) * 1.3
    ds["moons"] = GMM("moons", pts.tolist(), [0.09] * 40, [0] * 20 + [1] * 20)
    A, B, Cc, D = [-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, -1.0]
    ds["overlap"] = GMM("overlap", [A, B, Cc, B, Cc, D], [0.3] * 6, [0, 0, 0, 1, 1, 1])
    return ds


# ----------------------------------------------------------------------------- nets
class Fourier(nn.Module):
    def __init__(self, n=16):
        super().__init__()
        self.register_buffer("f", torch.randn(n) * 2.0)

    def forward(self, t):
        a = 2 * math.pi * t * self.f[None]
        return torch.cat([a.sin(), a.cos()], 1)


class MLP(nn.Module):
    def __init__(self, din, dout, width=256, depth=4):
        super().__init__()
        layers, d = [], din
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers += [nn.Linear(d, dout)]
        self.net = nn.Sequential(*layers)

    def forward(self, h):
        return self.net(h)


class Denoiser(nn.Module):
    """EDM-preconditioned D(x, sigma, c). Class index C is the null (unconditional) token.
    Residual MLP; (sigma, class) conditioning is added inside every block."""

    def __init__(self, n_classes, sd, width=256, depth=4):
        super().__init__()
        self.sd = sd
        self.emb = nn.Embedding(n_classes + 1, 64)
        self.ff = Fourier()
        self.cond = nn.Sequential(nn.Linear(32 + 64, width), nn.SiLU(), nn.Linear(width, width))
        self.inp = nn.Linear(2, width)
        self.blocks = nn.ModuleList([nn.ModuleList([nn.Linear(width, width), nn.Linear(width, width),
                                                    nn.Linear(width, width)]) for _ in range(depth)])
        self.out = nn.Linear(width, 2)

    def forward(self, x, sigma, c):
        sd = self.sd
        cs = sd ** 2 / (sigma ** 2 + sd ** 2)
        co = sigma * sd / (sigma ** 2 + sd ** 2).sqrt()
        ci = 1 / (sigma ** 2 + sd ** 2).sqrt()
        e = self.cond(torch.cat([self.ff(sigma.log() / 4), self.emb(c)], 1))
        h = self.inp(ci * x) + e
        for l1, lc, l2 in self.blocks:
            h = h + l2(torch.nn.functional.silu(l1(torch.nn.functional.silu(h)) + lc(e)))
        return cs * x + co * self.out(torch.nn.functional.silu(h))


class Multiplier(nn.Module):
    """Function-valued Lagrange multiplier lambda(x_t, sigma) in R^2 for C1."""

    def __init__(self, sd):
        super().__init__()
        self.sd = sd
        self.ff = Fourier()
        self.f = MLP(2 + 32, 2, width=128, depth=3)
        nn.init.zeros_(self.f.net[-1].weight)
        nn.init.zeros_(self.f.net[-1].bias)

    def forward(self, x, sigma):
        ci = 1 / (sigma ** 2 + self.sd ** 2).sqrt()
        return self.sd * self.f(torch.cat([ci * x, self.ff(sigma.log() / 4)], 1))


def c_out2(sigma, sd):
    return (sigma * sd) ** 2 / (sigma ** 2 + sd ** 2)


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    def copy_to(self, model):
        model.load_state_dict(self.shadow)


def train_levels(K):
    return torch.logspace(math.log10(SMIN), math.log10(SMAX), K)


def train_condunc(g, steps, K=32, b=256, seed=0, log=print):
    """Method B: one net, cond and uncond (null token) trained by weighted MSE."""
    torch.manual_seed(seed)
    net = Denoiser(g.C, g.sd).to(DEV)
    ema = EMA(net)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-5)
    lev = train_levels(K).to(DEV)
    for it in range(steps):
        x0, c = g.sample(K * b)
        x0, c = x0.float().to(DEV), c.to(DEV)
        c = torch.where(torch.rand(K * b, device=DEV) < 0.5, torch.full_like(c, g.C), c)
        sig = lev.repeat_interleave(b)[:, None]
        x = x0 + sig * torch.randn_like(x0)
        D = net(x, sig, c)
        loss = ((D - x0) ** 2).sum(1, keepdim=True).div(c_out2(sig, g.sd)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step(); ema.update(net)
        if it % 1000 == 0 or it == steps - 1:
            log(f"  [B {g.name}] it {it} loss {loss.item():.4f}")
    ema.copy_to(net)
    return net.eval()


def train_lagrange(g, opt_id, steps, K=32, b=256, seed=0, rho=1.0, eta=0.02, rho1=2.0, outer=200, log=print):
    """Method C: train D(x, sigma, c) from scratch on the Lagrangian of option opt_id."""
    torch.manual_seed(seed)
    use_c1 = opt_id in (2, 4, 5)
    use_var = opt_id in (3, 4)
    use_cov = opt_id == 5
    net = Denoiser(g.C, g.sd).to(DEV)
    ema = EMA(net)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-5)
    lev = train_levels(K).to(DEV)
    V0 = g.V0
    S0 = g.S0.float().to(DEV)
    I2 = torch.eye(2, device=DEV)
    mu = torch.zeros(K, device=DEV)
    M = torch.zeros(K, 2, 2, device=DEV)
    if use_c1:
        # Augmented Lagrangian for C1: g(x) = E[D - x0 | x_t] = 0, L = MSE + 2<lam, g> + rho1 ||g||^2.
        # res(x) estimates g by regression; lam_k is frozen between outer updates lam_k <- lam_k + rho1 g.
        res = Multiplier(g.sd).to(DEV)
        lam = Multiplier(g.sd).to(DEV)
        lam_k = Multiplier(g.sd).to(DEV)
        lam_k.load_state_dict(lam.state_dict())
        ropt = torch.optim.Adam(res.parameters(), lr=1e-3)
        lopt = torch.optim.Adam(lam.parameters(), lr=1e-3)
    hist = []
    for it in range(steps):
        x0, c = g.sample(K * b)
        x0, c = x0.float().to(DEV), c.to(DEV)
        sig = lev.repeat_interleave(b)[:, None]
        x = x0 + sig * torch.randn_like(x0)
        D = net(x, sig, c)
        w = 1.0 / c_out2(sig, g.sd)          # (n,1) per-level weight on the whole Lagrangian
        wk = w.view(K, b)[:, 0]
        r = D - x0
        loss = (w * (r ** 2).sum(1, keepdim=True)).mean()
        if use_c1:
            rh = res(x, sig)
            with torch.no_grad():
                Lk = lam_k(x, sig)
            loss = loss + (w * 2 * ((Lk + rho1 * rh.detach()) * D).sum(1, keepdim=True)).mean()
            lloss = (w * ((rh - r.detach()) ** 2).sum(1, keepdim=True)).mean()
            lloss = lloss + (w * ((lam(x, sig) - (Lk + rho1 * rh).detach()) ** 2).sum(1, keepdim=True)).mean()
        Dk = D.view(K, b, 2)
        if use_var or use_cov:
            Dc = Dk - Dk.mean(1, keepdim=True)
            cov = torch.einsum("kbi,kbj->kij", Dc, Dc) / (b - 1)
            h = b // 2
            Da = Dk[:, :h] - Dk[:, :h].mean(1, keepdim=True)
            Db = Dk[:, h:] - Dk[:, h:].mean(1, keepdim=True)
            cova = torch.einsum("kbi,kbj->kij", Da, Da) / (h - 1)
            covb = torch.einsum("kbi,kbj->kij", Db, Db) / (h - 1)
        if use_var:
            var = cov.diagonal(dim1=1, dim2=2).sum(-1)
            va = cova.diagonal(dim1=1, dim2=2).sum(-1)
            vb = covb.diagonal(dim1=1, dim2=2).sum(-1)
            loss = loss + (wk * mu * (var - V0)).sum() / K
            loss = loss + (wk * 0.5 * rho * (va - V0) * (vb - V0) / V0).sum() / K
        if use_cov:
            loss = loss + (wk * (M * (cov - S0)).sum((1, 2))).sum() / K
            loss = loss + (wk * 0.5 * rho * ((cova - S0) * (covb - S0)).sum((1, 2)) / V0).sum() / K
        opt.zero_grad(set_to_none=True)
        if use_c1:
            lopt.zero_grad(set_to_none=True); ropt.zero_grad(set_to_none=True)
            lloss.backward()
        loss.backward()
        opt.step(); sched.step(); ema.update(net)
        if use_c1:
            lopt.step(); ropt.step()
            if (it + 1) % outer == 0:
                lam_k.load_state_dict(lam.state_dict())
        frac = 0.5 * (1 + math.cos(math.pi * it / steps))
        e = eta * (0.1 + 0.9 * frac)
        with torch.no_grad():
            if use_var:
                mu += e * (var.detach() - V0) / V0
                mu.clamp_(min=-0.99)
            if use_cov:
                M += e * 0.5 * ((cov.detach() - S0) + (cov.detach() - S0).transpose(1, 2)) / V0
                ev, U = torch.linalg.eigh(I2 + M)
                M.copy_(U @ torch.diag_embed(ev.clamp(min=0.02)) @ U.transpose(1, 2) - I2)
        if it % 1000 == 0 or it == steps - 1:
            msg = f"  [C{opt_id} {g.name}] it {it} loss {loss.item():.4f}"
            if use_var:
                msg += f" var/V0 lo {var[0].item()/V0:.3f} hi {var[-1].item()/V0:.3f} mu[0] {mu[0].item():.3f} mu[-1] {mu[-1].item():.3f}"
            if use_c1:
                msg += f" |g|^2 {(w * rh.detach() ** 2).mean().item():.4f} |lam| {Lk.norm(dim=1).mean().item():.3f}"
            if use_cov:
                msg += f" covErr {(cov - S0).norm(dim=(1,2)).mean().item()/V0:.3f}"
            log(msg)
    ema.copy_to(net)
    out = {"net": net.eval(), "levels": lev.cpu(), "mu": mu.cpu(), "M": M.cpu()}
    return out


# ----------------------------------------------------------------------------- constants
def sqrtm_psd(A):
    ev, U = torch.linalg.eigh(A)
    return U @ torch.diag_embed(ev.clamp(min=0).sqrt()) @ U.transpose(-1, -2)


def ot_map(H, Su, eps=1e-12):
    """T = H^{-1/2} (H^{1/2} Su H^{1/2})^{1/2} H^{-1/2}."""
    H = H + eps * torch.eye(2, dtype=H.dtype)
    Hh = sqrtm_psd(H)
    Hih = torch.linalg.inv(Hh)
    return Hih @ sqrtm_psd(Hh @ Su @ Hh) @ Hih


def cov(a, b=None):
    b = a if b is None else b
    a = a - a.mean(0)
    b = b - b.mean(0)
    return a.T @ b / (a.shape[0] - 1)


def constants_exact(g, sigma, n=200000, gen=None):
    """Theory-form estimators (residual based; stable at small sigma)."""
    x0, c = g.sample(n, gen=gen)
    x = x0 + sigma * torch.randn(n, 2, dtype=torch.float64, generator=gen)
    Dc = g.denoise(x, sigma, c)
    Du = g.denoise(x, sigma)
    h = Dc - Du
    H = h.T @ h / n
    Su = (x0 - Du).T @ (x0 - Du) / n
    eps_c = ((x0 - Dc) ** 2).sum(1).mean()
    alpha = math.sqrt(float(torch.trace(Su) / torch.trace(H).clamp(min=1e-30)))
    beta = math.sqrt(g.V0 / max(g.V0 - float(eps_c), 1e-30))
    T = ot_map(H, Su)
    return dict(alpha=alpha, beta=beta, T=T.numpy().tolist(), H=float(torch.trace(H)),
                R2=float(torch.trace(Su)), eps_c=float(eps_c))


def constants_learned(g, net, sigma, n=100000, gen=None):
    """Plug-in estimators for learned D_c, D_u that enforce C2 exactly on the MC sample."""
    x0, c = g.sample(n, gen=gen)
    x = x0 + sigma * torch.randn(n, 2, dtype=torch.float64, generator=gen)
    with torch.no_grad():
        xs = x.float().to(DEV)
        sg = torch.full((n, 1), float(sigma), device=DEV)
        Dc = net(xs, sg, c.to(DEV)).double().cpu()
        Du = net(xs, sg, torch.full_like(c, g.C).to(DEV)).double().cpu()
    S0 = cov(x0)
    V0 = float(torch.trace(S0))
    m = x0.mean(0)
    # option 3: m + beta (Dc - m)
    beta = math.sqrt(V0 / float(((Dc - m) ** 2).sum(1).mean()))
    # option 4: Var(Du + a h) = V0 exactly
    h = Dc - Du
    qa = float(torch.trace(cov(h)))
    qb = 2 * float(torch.trace(cov(Du, h)))
    qc = float(torch.trace(cov(Du))) - V0
    disc = qb * qb - 4 * qa * qc
    alpha = (-qb + math.sqrt(max(disc, 0.0))) / (2 * qa) if qa > 1e-30 else 1.0
    # option 5
    Su = S0 - cov(Du)
    ev, U = torch.linalg.eigh(0.5 * (Su + Su.T))
    Su = U @ torch.diag(ev.clamp(min=0)) @ U.T
    T = ot_map(cov(h), Su)
    return dict(alpha=alpha, beta=beta, T=T.numpy().tolist(), H=qa)


class Interp:
    """Piecewise-linear interpolation in log sigma of per-level constants."""

    def __init__(self, sig, alpha, beta, T):
        self.ls = np.log(np.asarray(sig))
        self.la = np.log(np.asarray(alpha))
        self.lb = np.log(np.asarray(beta))
        self.T = np.asarray(T)  # (L,2,2)

    def __call__(self, s):
        l = np.clip(np.log(s), self.ls[0], self.ls[-1])
        a = float(np.exp(np.interp(l, self.ls, self.la)))
        b = float(np.exp(np.interp(l, self.ls, self.lb)))
        T = np.stack([[np.interp(l, self.ls, self.T[:, i, j]) for j in range(2)] for i in range(2)])
        return a, b, T


# ----------------------------------------------------------------------------- denoiser factories
def make_fn_exact(g, opt_id, K):
    m = g.m

    def fn(x, s, c):
        xd = x.double()
        Dc = g.denoise(xd, s, c)
        if opt_id in (1, 2):
            return Dc.float()
        a, b, T = K(s)
        if opt_id == 3:
            return (m + b * (Dc - m)).float()
        Du = g.denoise(xd, s)
        if opt_id == 4:
            return (Du + a * (Dc - Du)).float()
        return (Du + (Dc - Du) @ torch.tensor(T).T).float()
    return fn


def make_fn_learned(g, net, opt_id, K):
    m = g.m.float()

    @torch.no_grad()
    def fn(x, s, c):
        xs = x.to(DEV)
        sg = torch.full((x.shape[0], 1), float(s), device=DEV)
        Dc = net(xs, sg, c.to(DEV)).cpu()
        if opt_id in (1, 2):
            return Dc
        a, b, T = K(s)
        if opt_id == 3:
            return m + b * (Dc - m)
        Du = net(xs, sg, torch.full_like(c, g.C).to(DEV)).cpu()
        if opt_id == 4:
            return Du + a * (Dc - Du)
        return Du + (Dc - Du) @ torch.tensor(T, dtype=torch.float32).T
    return fn


def make_fn_net(net):
    @torch.no_grad()
    def fn(x, s, c):
        sg = torch.full((x.shape[0], 1), float(s), device=DEV)
        return net(x.to(DEV), sg, c.to(DEV)).cpu()
    return fn


# ----------------------------------------------------------------------------- sampling + metrics
def edm_sigmas(N, rho=7.0, smin=0.01, smax=SMAX):
    i = np.arange(N)
    s = (smax ** (1 / rho) + i / max(N - 1, 1) * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
    return np.append(s, 0.0)


def heun(fn, c, N, gen):
    s = edm_sigmas(N)
    x = torch.randn(c.shape[0], 2, generator=gen) * s[0]
    for i in range(N):
        d = (x - fn(x, s[i], c)) / s[i]
        xn = x + (s[i + 1] - s[i]) * d
        if s[i + 1] > 0:
            d2 = (xn - fn(xn, s[i + 1], c)) / s[i + 1]
            xn = x + (s[i + 1] - s[i]) * 0.5 * (d + d2)
        x = xn
    return x


def sw2(a, b, nproj=256, seed=0):
    gen = torch.Generator().manual_seed(seed)
    th = torch.rand(nproj, generator=gen) * math.pi
    P = torch.stack([th.cos(), th.sin()], 1).double()
    pa = torch.sort(a.double() @ P.T, 0)[0]
    pb = torch.sort(b.double() @ P.T, 0)[0]
    n = min(pa.shape[0], pb.shape[0])
    return float(((pa[:n] - pb[:n]) ** 2).mean().sqrt())


def sample_metrics(g, xs, cs, ref):
    out = {"sw2": [], "nll": [], "var_ratio": [], "acc": []}
    for k in range(g.C):
        xk = xs[cs == k].double()
        good = torch.isfinite(xk).all(1)
        xk = xk[good]
        rk = ref[k]
        out["sw2"].append(sw2(xk, rk))
        out["nll"].append(float(-g.logpdf_class(xk, torch.full((xk.shape[0],), k)).mean()))
        out["var_ratio"].append(float(torch.trace(cov(xk)) / torch.trace(cov(rk))))
        out["acc"].append(float((g.class_post(xk, 1e-3).argmax(1) == k).double().mean()))
    return {k: float(np.mean(v)) for k, v in out.items()}


def denoiser_diag(g, fn, sigma, n=20000, gen=None):
    x0, c = g.sample(n, gen=gen)
    x = x0 + sigma * torch.randn(n, 2, dtype=torch.float64, generator=gen)
    D = fn(x.float(), sigma, c).double()
    Du = g.denoise(x, sigma)
    Dc_star = g.denoise(x, sigma, c)
    pc = g.class_post(x, sigma)
    Ecd = torch.zeros_like(Du)
    for k in range(g.C):
        Ecd += pc[:, k:k + 1] * fn(x.float(), sigma, torch.full_like(c, k)).double()
    S0 = cov(x0)
    R2 = float(((x0 - Du) ** 2).sum(1).mean())
    return dict(
        mse=float(((D - x0) ** 2).sum(1).mean()) / g.V0,
        mse_star=float(((Dc_star - x0) ** 2).sum(1).mean()) / g.V0,
        var_ratio=float(torch.trace(cov(D)) / torch.trace(S0)),
        cov_err=float((cov(D) - S0).norm() / S0.norm()),
        c1=float(((Ecd - Du) ** 2).sum(1).mean()) / max(R2, 1e-30),
    )


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--datasets", default="ring8,moons,overlap")
    ap.add_argument("--nsteps", default="4,8,16,32,64")
    ap.add_argument("--nsamp", type=int, default=2000, help="samples per class")
    ap.add_argument("--nexport", type=int, default=600, help="exported points per class")
    ap.add_argument("--methods", default="A,B,C")
    ap.add_argument("--opts", default="1,2,3,4,5", help="options trained in method C")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()

    dsets = make_datasets()
    Ns = [int(v) for v in args.nsteps.split(",")]
    methods = args.methods.split(",")
    const_sig = np.logspace(math.log10(SMIN), math.log10(SMAX), 64)
    diag_sig = np.logspace(math.log10(0.01), math.log10(SMAX), 20)
    result = {"config": vars(args), "datasets": {}}

    for name in args.datasets.split(","):
        g = dsets[name]
        t0 = time.time()
        log(f"=== {name}  V0={g.V0:.3f}  C={g.C}")
        R = {"V0": g.V0, "C": g.C, "means": g.mu.tolist(), "stds": g.s2.sqrt().tolist(),
             "labels": g.lab.tolist(), "constants": {}, "diag": {}, "samples": {}, "metrics": {},
             "const_sigma": const_sig.tolist(), "diag_sigma": diag_sig.tolist()}
        ref = {k: g.sample(args.nsamp, c=k, gen=torch.Generator().manual_seed(100 + k))[0] for k in range(g.C)}
        ref2 = {k: g.sample(args.nsamp, c=k, gen=torch.Generator().manual_seed(200 + k))[0] for k in range(g.C)}
        floor = {"sw2": float(np.mean([sw2(ref[k], ref2[k]) for k in range(g.C)])),
                 "nll": float(np.mean([-g.logpdf_class(ref2[k], torch.full((args.nsamp,), k)).mean() for k in range(g.C)])),
                 "var_ratio": float(np.mean([torch.trace(cov(ref2[k])) / torch.trace(cov(ref[k])) for k in range(g.C)])),
                 "acc": float(np.mean([(g.class_post(ref2[k], 1e-3).argmax(1) == k).double().mean() for k in range(g.C)]))}
        R["floor"] = floor
        R["true"] = [ref2[k][: args.nexport].numpy().round(3).tolist() for k in range(g.C)]

        fns = {}
        # --- A: closed form
        if "A" in methods:
            gen = torch.Generator().manual_seed(1)
            cs = [constants_exact(g, s, gen=gen) for s in const_sig]
            R["constants"]["A"] = {k: [c[k] for c in cs] for k in cs[0]}
            KA = Interp(const_sig, R["constants"]["A"]["alpha"], R["constants"]["A"]["beta"], R["constants"]["A"]["T"])
            for o in OPTS:
                fns[("A", o)] = make_fn_exact(g, o, KA)
            log(f"  A constants done ({time.time()-t0:.0f}s)  alpha range {min(R['constants']['A']['alpha']):.3f}..{max(R['constants']['A']['alpha']):.3g}")
        # --- B: cond + uncond nets, then closed-form maps
        if "B" in methods:
            netB = train_condunc(g, args.steps, log=log)
            gen = torch.Generator().manual_seed(2)
            cs = [constants_learned(g, netB, s, gen=gen) for s in const_sig]
            R["constants"]["B"] = {k: [c[k] for c in cs] for k in cs[0]}
            KB = Interp(const_sig, R["constants"]["B"]["alpha"], R["constants"]["B"]["beta"], R["constants"]["B"]["T"])
            for o in OPTS:
                fns[("B", o)] = make_fn_learned(g, netB, o, KB)
            log(f"  B done ({time.time()-t0:.0f}s)")
        # --- C: Lagrangian from scratch
        if "C" in methods:
            R["multipliers"] = {}
            for o in [int(v) for v in args.opts.split(",")]:
                outC = train_lagrange(g, o, args.steps, log=log)
                fns[("C", o)] = make_fn_net(outC["net"])
                R["multipliers"][str(o)] = {"levels": outC["levels"].tolist(), "mu": outC["mu"].tolist(),
                                            "M": outC["M"].tolist()}
            log(f"  C done ({time.time()-t0:.0f}s)")

        # --- diagnostics and sampling
        for (mth, o), fn in fns.items():
            key = f"{mth}{o}"
            gen = torch.Generator().manual_seed(3)
            R["diag"][key] = [denoiser_diag(g, fn, s, gen=gen) for s in diag_sig]
            R["samples"][key] = {}
            R["metrics"][key] = {}
            for N in Ns:
                gen = torch.Generator().manual_seed(4)
                cs = torch.arange(g.C).repeat_interleave(args.nsamp)
                xs = heun(fn, cs, N, gen)
                R["metrics"][key][str(N)] = sample_metrics(g, xs, cs, ref)
                R["samples"][key][str(N)] = [xs[cs == k][: args.nexport].numpy().round(3).tolist() for k in range(g.C)]
            mN = R["metrics"][key][str(Ns[-1])]
            log(f"  {key}: N={Ns[-1]} sw2 {mN['sw2']:.3f} nll {mN['nll']:.3f} var {mN['var_ratio']:.3f} acc {mN['acc']:.3f}")
        result["datasets"][name] = R
        log(f"=== {name} finished in {time.time()-t0:.0f}s (floor sw2 {floor['sw2']:.3f} nll {floor['nll']:.3f})")
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(result, f, allow_nan=True)
    log("done")


if __name__ == "__main__":
    main()
