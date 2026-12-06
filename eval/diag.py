"""Per-sigma denoiser diagnostic against a reference 2-call CFG model.

Reports per noise level:
  mseU/ref : MSE(D_u, x_0) / MSE(D_u_ref, x_0)
  aEff     : effective guidance scale <D - D_u_ref, h> / ||h||^2
  gap4     : relative squared distance to D_u_ref + w * h
  perp4    : component of D - D_u_ref orthogonal to h
  varD/V0  : output variance ratio Var(D) / Var(x_0)
  2cov/V0  : 2 Cov(D_u, D - D_u) / Var(x_0)  (0 when C1 holds)
  1/cos    : scale-invariant VMG estimator ||x_0 - D_u|| ||D - D_u|| / <D - D_u, x_0 - D_u>

Usage:
  python eval/diag.py --ref REF.pkl --data img64.zip --w 4.05 --ckpt name1=path1.pkl [name2=path2.pkl ...]
"""
import argparse, os, pickle, sys
import numpy as np, torch

sys.path.insert(0, os.environ.get("EDM2_CODE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "edm2")))
from training.dataset import ImageFolderDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="Reference label-dropout snapshot .pkl")
    ap.add_argument("--data", required=True, help="Dataset zip/dir")
    ap.add_argument("--ckpt", nargs="+", required=True, help="name=path.pkl pairs")
    ap.add_argument("--w", type=float, default=4.05, help="Reference CFG weight")
    ap.add_argument("--num", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    dev = torch.device("cuda")
    load = lambda p: pickle.load(open(p, "rb"))["ema"].to(dev).eval().requires_grad_(False)
    ref = load(args.ref)
    ds = ImageFolderDataset(path=args.data, use_labels=True)
    idx = np.random.RandomState(0).choice(len(ds), args.num, replace=False)
    X = torch.stack([torch.as_tensor(ds[int(i)][0]) for i in idx]).float() / 127.5 - 1
    Y = torch.stack([torch.as_tensor(ds[int(i)][1]) for i in idx]).float()
    V0 = float(X.flatten(1).double().var(0).sum())

    i = np.arange(32)
    grid = (80 ** (1 / 7) + i / 31 * (0.002 ** (1 / 7) - 80 ** (1 / 7))) ** 7
    sigmas = [grid[j] for j in [0, 4, 8, 12, 16, 19, 21, 23, 26, 29]]

    ref_cache = {}
    for s in sigmas:
        gen = torch.Generator(dev).manual_seed(1)
        Dc_l, Du_l = [], []
        for k in range(0, args.num, args.batch):
            x0, y = X[k:k + args.batch].to(dev), Y[k:k + args.batch].to(dev)
            xt = x0 + float(s) * torch.randn(x0.shape, device=dev, generator=gen)
            sg = torch.full([len(x0)], float(s), device=dev)
            with torch.no_grad():
                Dc_l.append(ref(xt, sg, y).float().cpu())
                Du_l.append(ref(xt, sg, torch.zeros_like(y)).float().cpu())
        ref_cache[s] = (torch.cat(Dc_l), torch.cat(Du_l))

    X0 = X.flatten(1).double()
    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        net = load(path)
        print(f"\n=== {name} ===")
        print(" sigma mseU/ref  aEff   gap   perp varD/V0 2cov/V0  1/cos")
        num_r2 = num_g2 = num_gr = 0.0
        for s in sigmas:
            gen = torch.Generator(dev).manual_seed(1)
            Dt_l, Ut_l = [], []
            for k in range(0, args.num, args.batch):
                x0, y = X[k:k + args.batch].to(dev), Y[k:k + args.batch].to(dev)
                xt = x0 + float(s) * torch.randn(x0.shape, device=dev, generator=gen)
                sg = torch.full([len(x0)], float(s), device=dev)
                with torch.no_grad():
                    Dt_l.append(net(xt, sg, y).float().cpu())
                    Ut_l.append(net(xt, sg, torch.zeros_like(y)).float().cpu())
            Dt = torch.cat(Dt_l).flatten(1).double()
            Ut = torch.cat(Ut_l).flatten(1).double()
            Dc, Du = ref_cache[s][0].flatten(1).double(), ref_cache[s][1].flatten(1).double()
            h = Dc - Du
            Dref = Du + args.w * h
            mse_u_ref = float(((Du - X0) ** 2).sum(1).mean())
            mse_u_t = float(((Ut - X0) ** 2).sum(1).mean())
            a_eff = float(((Dt - Du) * h).sum() / (h * h).sum().clamp(min=1e-20))
            denom = float(((Dref - Dc) ** 2).sum())
            gap = float(((Dt - Dref) ** 2).sum()) / max(denom, 1e-20)
            perp = float((((Dt - Du) - a_eff * h) ** 2).sum()) / max(denom, 1e-20)
            G, Ru = Dt - Ut, X0 - Ut
            var_d = float(Dt.var(0).sum()) / V0
            var_u = float(Ut.var(0).sum()) / V0
            var_g = float(G.var(0).sum()) / V0
            cov2 = var_d - var_u - var_g
            r2, g2, gr = float((Ru * Ru).sum()), float((G * G).sum()), float((G * Ru).sum())
            inv_cos = np.sqrt(r2 * g2) / max(gr, 1e-12)
            num_r2 += r2; num_g2 += g2; num_gr += gr
            print(f"{s:6.3f} {mse_u_t/mse_u_ref:8.3f} {a_eff:5.2f} {gap:5.3f} {perp:6.3f} {var_d:7.3f} {cov2:+7.3f} {inv_cos:6.2f}")
        print(f"  Global 1/cos: {np.sqrt(num_r2 * num_g2) / max(num_gr, 1e-12):.3f}")
        del net
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
