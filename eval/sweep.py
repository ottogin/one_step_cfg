"""FID, FD_DINOv2 and improved precision / recall (k = 3) for a list of sampling configurations.

Entries file, one per line:  NAME  NET_PKL  MODE  W
  MODE single : the network alone, one call per step (W ignored); for a guided-head net this is G
  MODE cond   : for a guided-head net, its plain conditional head D_c alone
  MODE cfg    : classifier-free guidance D_u + W (D_c - D_u), D_u = the same network with the zero label
  MODE sched  : the same with a weight per noise level; W is a .npy file with rows (sigma, alpha)
  MODE mean   : C2-only closed form m + beta (D_c - m), m = mean training image (--mean); W = constant beta or
                a .npy file with rows (sigma, beta). One network call per step.
EDM2 Heun sampler, 32 steps, seeds 0..N-1 for every entry (common random numbers), labels as in generate_images.
Results append to <out>/metrics_task<NN>.jsonl; finished names are skipped on restart.

usage: python sweep.py --entries E.txt --task 0 --ntasks 8 --out DIR --real REAL.npz [--num 10000]
"""
import argparse, json, os, pickle, sys, time
import numpy as np, torch, scipy.linalg

sys.path.insert(0, os.environ.get("EDM2_CODE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "edm2")))
_sq = scipy.linalg.sqrtm
scipy.linalg.sqrtm = lambda A, disp=True, **kw: (_sq(A, **kw) if disp else (_sq(A, **kw), 0.0))
import dnnlib
from torch_utils import distributed as dist
import generate_images as G
import calculate_metrics as CM

REF = "https://nvlabs-fi-cdn.nvidia.com/edm2/dataset-refs/img64.pkl"
METRICS = ["fid", "fd_dinov2"]


class ZeroLabel(torch.nn.Module):
    """The unconditional branch of a label-dropout network: same net, zero label vector."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.img_resolution, self.img_channels, self.label_dim = net.img_resolution, net.img_channels, net.label_dim

    def forward(self, x, sigma, labels=None, **kw):
        return self.net(x, sigma, None if labels is None else torch.zeros_like(labels), **kw)


class ScheduledCFG(torch.nn.Module):
    """D_u + alpha(sigma) (D_c - D_u) with alpha interpolated in log sigma."""

    def __init__(self, net, path):
        super().__init__()
        self.net = net
        self.img_resolution, self.img_channels, self.label_dim = net.img_resolution, net.img_channels, net.label_dim
        sig, al = np.load(path); o = np.argsort(sig); self.ls, self.la = np.log(sig[o]), np.log(al[o])

    def forward(self, x, sigma, labels=None, **kw):
        w = float(np.exp(np.interp(np.log(float(sigma.flatten()[0])), self.ls, self.la)))
        Dc = self.net(x, sigma, labels, **kw)
        if abs(w - 1) < 1e-6:
            return Dc
        return self.net(x, sigma, torch.zeros_like(labels), **kw).lerp(Dc, w)


class MeanScaled(torch.nn.Module):
    """m + beta(sigma) (D_c - m): variance scaling around the data mean (C2 without C1)."""

    def __init__(self, net, beta, mean):
        super().__init__()
        self.net = net
        self.img_resolution, self.img_channels, self.label_dim = net.img_resolution, net.img_channels, net.label_dim
        self.register_buffer("m", torch.from_numpy(np.load(mean)).float()[None])
        if beta.endswith(".npy"):
            sig, be = np.load(beta); o = np.argsort(sig); self.ls, self.lb = np.log(sig[o]), np.log(be[o])
        else:
            self.ls, self.lb = np.array([0.0]), np.array([np.log(float(beta))])

    def forward(self, x, sigma, labels=None, **kw):
        b = float(np.exp(np.interp(np.log(float(sigma.flatten()[0])), self.ls, self.lb)))
        Dc = self.net(x, sigma, labels, **kw)
        m = self.m.to(Dc.device, Dc.dtype)
        return m + b * (Dc - m)


def guarded_sampler(**kw):
    return torch.nan_to_num(G.edm_sampler(**kw), nan=0.0, posinf=1e3, neginf=-1e3)


@torch.no_grad()
def features(images, metric, dev, bs=500):
    det = CM.get_detector(metric, verbose=False)
    return torch.cat([det(images[i:i + bs].to(dev)).float() for i in range(0, len(images), bs)])


@torch.no_grad()
def kth_radius(X, k, bs=2000):
    return torch.cat([torch.cdist(X[i:i + bs], X).kthvalue(k + 1, dim=1).values for i in range(0, len(X), bs)])


@torch.no_grad()
def precision_recall(real, gen, k=3, bs=2000):
    rr, rg = kth_radius(real, k), kth_radius(gen, k)
    prec = torch.cat([(torch.cdist(gen[i:i + bs], real) <= rr[None]).any(1) for i in range(0, len(gen), bs)])
    rec = torch.cat([(torch.cdist(real[i:i + bs], gen) <= rg[None]).any(1) for i in range(0, len(real), bs)])
    return float(prec.float().mean()), float(rec.float().mean())


def stats_of(f):
    f = f.double().cpu().numpy()
    return dict(mu=f.mean(0), sigma=np.cov(f, rowvar=False))


def load_net(path, dev):
    with open(path, "rb") as f:
        return pickle.load(f)["ema"].to(dev).eval().requires_grad_(False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", required=True); ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--out", required=True); ap.add_argument("--real", required=True)
    ap.add_argument("--mean", default=None); ap.add_argument("--num", type=int, default=10000); ap.add_argument("--batch", type=int, default=512); ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args(); dist.init(); dev = torch.device("cuda")
    entries = [l.split() for l in open(a.entries) if l.strip() and not l.startswith("#")]
    mine = entries[a.task::a.ntasks]
    os.makedirs(a.out, exist_ok=True); resf = f"{a.out}/metrics_task{a.task:02d}.jsonl"
    done = set()
    for fn in os.listdir(a.out):
        if fn.startswith("metrics_task") and fn.endswith(".jsonl"):
            done |= {json.loads(l)["name"] for l in open(f"{a.out}/{fn}")}
    real = dict(np.load(a.real)); real = {m: torch.from_numpy(real[m]).float().to(dev) for m in METRICS}
    ref = CM.load_stats(REF, verbose=False)
    enc = dnnlib.util.construct_class_by_name(class_name="training.encoders.StandardRGBEncoder")
    for name, path, mode, w in mine:
        if name in done or not os.path.exists(path):
            print(f"skip {name} ({'done' if name in done else 'missing ' + path})", flush=True); continue
        sched = w if mode in ("sched", "mean") else None
        w = float(w) if mode == "cfg" else 1.0
        net = load_net(path, dev)
        if (getattr(net, "guided_head", False) or getattr(net, "guide_embed", False)) and mode in ("cfg", "sched", "cond"):
            net.use_guided = False                                   # use the D heads (cond / zero-label uncond)
        if mode == "sched": net = ScheduledCFG(net, sched)
        if mode == "mean": net = MeanScaled(net, sched, a.mean).to(dev)
        gnet = ZeroLabel(net) if mode == "cfg" else None
        t0 = time.time(); imgs = []
        for r in G.generate_images(net=net, gnet=gnet, encoder=enc, seeds=range(a.num), max_batch_size=a.batch,
                                   encoder_batch_size=min(a.batch, 32), verbose=False, device=dev, sampler_fn=guarded_sampler, guidance=w):
            if r.images is not None: imgs.append(r.images.cpu())
        imgs = torch.cat(imgs)
        rec = dict(name=name, path=path, mode=mode, w=w, num=len(imgs), nfe_per_step=2 if (mode == "sched" or (mode == "cfg" and w != 1)) else 1, sched=sched)
        for m in METRICS:
            f = features(imgs, m, dev)
            rec[m] = float(CM.calculate_metrics_from_stats({m: stats_of(f)}, ref, metrics=[m], verbose=False)[m])
            rec[f"precision_{m}"], rec[f"recall_{m}"] = precision_recall(real[m], f, k=a.k)
        rec["secs"] = round(time.time() - t0, 1)
        np.save(f"{a.out}/grid_{name}.npy", imgs[:64].numpy())   # 64 images for a sample grid
        with open(resf, "a") as fh: fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
