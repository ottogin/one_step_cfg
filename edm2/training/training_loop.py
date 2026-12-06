# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Main training loop."""

import os
import re
import time
import copy
import inspect
import pickle
import psutil
import numpy as np
import torch
import dnnlib
from torch_utils import distributed as dist
from torch_utils import training_stats
from torch_utils import persistence
from torch_utils import misc

#----------------------------------------------------------------------------
# Uncertainty-based loss function (Equations 14,15,16,21) proposed in the
# paper "Analyzing and Improving the Training Dynamics of Diffusion Models".

@persistence.persistent_class
class EDM2Loss:
    def __init__(self, P_mean=-0.4, P_std=1.0, sigma_data=0.5, label_dropout=0.0):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data
        self.label_dropout = label_dropout

    def __call__(self, net, images, labels=None):
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        noise = torch.randn_like(images) * sigma
        if labels is not None and self.label_dropout > 0:
            keep = (torch.rand([images.shape[0], 1], device=images.device) >= self.label_dropout).to(labels.dtype)
            labels = labels * keep
        denoised, logvar = net(images + noise, sigma, labels, return_logvar=True)
        loss = (weight / logvar.exp()) * ((denoised - images) ** 2) + logvar
        return loss

#----------------------------------------------------------------------------
# Clean Lagrangian loss for single-call guided diffusion (C1 + C2).
#
# Eliminating the C1 consistency multiplier lambda(x_t) in closed form yields:
#   L(D) = ||D(x_t, c) - x_0||^2 + mu * ||D(x_t, c) - sg[D(x_t, 0)]||^2,   mu = 1/alpha - 1.
# Modes:
#   fixed     : constant guidance scale alpha = w.
#   c2_cos    : scale-invariant closed-form C2: alpha = 1 / cos(D - D_u, x_0 - D_u).
#   c2_global : windowed global variance matching: Var(D_u + k*(D - D_u)) = Var(x_0).

class CleanLagrangeLoss:
    def __init__(
        self,
        mode='c2_cos',
        w=4.05,
        alpha_init=1.0,
        alpha_max=8.0,
        eta=0.25,
        P_mean=-0.8,
        P_std=1.6,
        sigma_data=0.5,
        label_dropout=0.1,
        warmup_nimg=0,
        ramp_nimg=0,
        use_ema_du=True,
        uncond_logvar=True,
        curv_pow=0.0,
        win_steps=64,
        settle_steps=16,
        V0=0.0,
    ):
        self.cfg = dict(
            mode=mode, w=float(w), alpha_init=float(alpha_init), alpha_max=float(alpha_max), eta=float(eta),
            P_mean=P_mean, P_std=P_std, sigma_data=sigma_data, label_dropout=float(label_dropout),
            warmup_nimg=int(warmup_nimg), ramp_nimg=int(ramp_nimg),
            use_ema_du=bool(use_ema_du), uncond_logvar=bool(uncond_logvar), curv_pow=float(curv_pow),
            win_steps=int(win_steps), settle_steps=int(settle_steps),
        )
        self.V0 = float(V0)
        self.alpha = float(w) if mode == 'fixed' else float(np.clip(alpha_init, 1.0, alpha_max))
        self.nimg = 0
        self.step = 0
        self.win_step = 0
        self.cos_inited = False
        self.last_est = 1.0
        self.last_vr = 0.0
        self._cnt = None
        self._sU = None
        self._sG = None
        self._sc = None
        self._ema = None

    def __getstate__(self):
        return dict(
            cfg=dict(self.cfg), V0=self.V0, alpha=self.alpha, nimg=self.nimg, step=self.step,
            win_step=self.win_step, cos_inited=self.cos_inited, last_est=self.last_est, last_vr=self.last_vr,
        )

    def __setstate__(self, st):
        self.cfg = dict(st['cfg'])
        self.V0 = st['V0']
        self.alpha = float(st['alpha'])
        self.nimg = st['nimg']
        self.step = st['step']
        self.win_step = st.get('win_step', 0)
        self.cos_inited = st.get('cos_inited', False)
        self.last_est = st.get('last_est', 1.0)
        self.last_vr = st.get('last_vr', 0.0)
        self._cnt = self._sU = self._sG = self._sc = self._ema = None

    def attach(self, net, dataset_obj, device, num_images=20000, ema=None):
        self._ema = ema
        if self.cfg['mode'] == 'c2_global' and self.V0 <= 0:
            v = torch.zeros([], dtype=torch.float64, device=device)
            if dist.get_rank() == 0:
                idx = np.random.RandomState(123).choice(len(dataset_obj), size=min(num_images, len(dataset_obj)), replace=False)
                X = torch.stack([torch.as_tensor(dataset_obj[int(i)][0]) for i in idx]).to(device).to(torch.float64) / 127.5 - 1
                v = X.flatten(1).var(0).sum()
            if dist.get_world_size() > 1:
                torch.distributed.broadcast(v, src=0)
            self.V0 = float(v)
        dist.print0(f'CleanLagrangeLoss: {self.cfg}, V0={self.V0:.2f}, alpha={self.alpha:.3f}')

    def __call__(self, net, images, labels=None):
        c = self.cfg
        B = images.shape[0]
        dev = images.device
        sigma = (torch.randn([B, 1, 1, 1], device=dev) * c['P_std'] + c['P_mean']).exp()
        weight = (sigma ** 2 + c['sigma_data'] ** 2) / (sigma * c['sigma_data']) ** 2
        x = images + torch.randn_like(images) * sigma
        keep = (torch.rand([B], device=dev) >= c['label_dropout']).to(labels.dtype)

        in_warmup = self.nimg < c['warmup_nimg']
        if in_warmup:
            ramp = 0.0
        elif c['ramp_nimg'] > 0:
            ramp = min(1.0, (self.nimg - c['warmup_nimg']) / c['ramp_nimg'])
        else:
            ramp = 1.0

        a_eff = 1.0 + ramp * (self.alpha - 1.0)
        need_du = (not in_warmup) or (c['mode'] == 'c2_cos' and self.nimg >= max(0, c['warmup_nimg'] - 2 * c['win_steps'] * B * dist.get_world_size()))

        inner = net.module if hasattr(net, 'module') else net
        du_net = self._ema.emas[0] if (c['use_ema_du'] and self._ema is not None and hasattr(self._ema, 'emas')) else inner
        if need_du:
            with torch.no_grad():
                Du = du_net(x, sigma, torch.zeros_like(labels)).float()
        else:
            Du = None

        D, logvar = net(x, sigma, labels * keep[:, None], return_logvar=True)
        s = weight / logvar.exp()
        sd = s.detach()

        if Du is None or a_eff <= 1.0:
            loss = s * (D - images) ** 2 + logvar
        else:
            mu = (1.0 / a_eff - 1.0) * keep.view(-1, 1, 1, 1)
            cp = c['curv_pow']
            cscale = torch.where(keep > 0, torch.full_like(keep, a_eff ** cp), torch.ones_like(keep)).view(-1, 1, 1, 1) if cp != 0.0 else 1.0
            if c['uncond_logvar']:
                lv_mask = (1.0 - keep).view(-1, 1, 1, 1) / max(c['label_dropout'], 1e-4)
                loss_lv = lv_mask * (s * (D.detach() - images) ** 2 + logvar)
                loss = cscale * sd * ((D - images) ** 2 + mu * (D - Du) ** 2) + loss_lv
            else:
                loss = cscale * (s * (D - images) ** 2 + sd * mu * (D - Du) ** 2) + logvar

        with torch.no_grad():
            if c['mode'] == 'c2_cos' and need_du:
                m = keep > 0
                if self._sc is None:
                    self._sc = torch.zeros(3, dtype=torch.float64, device=dev)
                if self.win_step >= c['settle_steps'] and m.any():
                    s_flat = sigma.flatten()[m].double()
                    in_grid = (s_flat >= 0.002) & (s_flat <= 80.0)
                    if in_grid.any():
                        s_g = s_flat[in_grid]
                        ls_g = s_g.log()
                        # Importance-weight from training log-normal to EDM Heun schedule p(log sigma) ~ sigma^(1/7)
                        log_iw = (1.0 / 7.0) * ls_g + 0.5 * ((ls_g - c['P_mean']) / c['P_std']) ** 2
                        log_iw0 = 0.5 * (c['P_mean'] / c['P_std']) ** 2
                        iw = (log_iw - log_iw0).exp().clamp(max=10.0)
                        Ru = (images[m][in_grid].float() - Du[m][in_grid]).flatten(1).double()
                        Gd = (D.detach()[m][in_grid].float() - Du[m][in_grid]).flatten(1).double()
                        self._sc[0] += (iw * (Ru * Ru).sum(1)).sum()
                        self._sc[1] += (iw * (Ru * Gd).sum(1)).sum()
                        self._sc[2] += (iw * (Gd * Gd).sum(1)).sum()
                self.win_step += 1
                if self.win_step >= c['win_steps']:
                    sc = self._sc.clone()
                    if dist.get_world_size() > 1:
                        torch.distributed.all_reduce(sc)
                    r2, gr, g2 = float(sc[0]), float(sc[1]), float(sc[2])
                    if gr > 1e-8 and g2 > 1e-8 and r2 > 1e-8:
                        a_hat = float(np.clip(np.sqrt(r2 * g2) / gr, 1.0, c['alpha_max']))
                        self.last_est = a_hat
                        self.alpha = a_hat if not self.cos_inited else float(np.clip((1.0 - c['eta']) * self.alpha + c['eta'] * a_hat, 1.0, c['alpha_max']))
                        self.cos_inited = True
                    self._sc.zero_()
                    self.win_step = 0
            elif c['mode'] == 'c2_global' and ramp >= 1.0:
                m = keep > 0
                P = images[0].numel()
                if self._cnt is None:
                    self._cnt = torch.zeros([], dtype=torch.float64, device=dev)
                    self._sU = torch.zeros(P, dtype=torch.float64, device=dev)
                    self._sG = torch.zeros(P, dtype=torch.float64, device=dev)
                    self._sc = torch.zeros(3, dtype=torch.float64, device=dev)
                if self.win_step >= c['settle_steps'] and m.any():
                    U = Du[m].flatten(1).double()
                    Gd = (D.detach()[m].float() - Du[m]).flatten(1).double()
                    self._cnt += len(U)
                    self._sU += U.sum(0)
                    self._sG += Gd.sum(0)
                    self._sc[0] += (U * U).sum()
                    self._sc[1] += (U * Gd).sum()
                    self._sc[2] += (Gd * Gd).sum()
                self.win_step += 1
                if self.win_step >= c['win_steps']:
                    cnt, sU, sG, sc = self._cnt.clone(), self._sU.clone(), self._sG.clone(), self._sc.clone()
                    if dist.get_world_size() > 1:
                        for t in (cnt, sU, sG, sc):
                            torch.distributed.all_reduce(t)
                    if float(cnt) >= 64:
                        n = cnt
                        mU, mG, corr = sU / n, sG / n, n / (n - 1)
                        vu = (sc[0] / n - (mU * mU).sum()) * corr
                        cug = (sc[1] / n - (mU * mG).sum()) * corr
                        vg = (sc[2] / n - (mG * mG).sum()) * corr
                        self.last_vr = float((vu + 2 * cug + vg) / self.V0)
                        if float(vg) > 1e-8:
                            disc = (cug * cug - vg * (vu - self.V0)).clamp(min=0)
                            k = float(((-cug + disc.sqrt()) / vg).clamp(0.7, 1.4))
                            self.last_est = k
                            self.alpha = float(np.clip(self.alpha * (k ** c['eta']), 1.0, c['alpha_max']))
                    self._cnt.zero_(); self._sU.zero_(); self._sG.zero_(); self._sc.zero_()
                    self.win_step = 0

            if self.step % 16 == 0:
                training_stats.report0('CL/alpha', self.alpha)
                training_stats.report0('CL/alpha_eff', a_eff)
                training_stats.report0('CL/est', self.last_est)
                if c['mode'] == 'c2_global':
                    training_stats.report0('CL/varratio', self.last_vr)

        self.nimg += B * dist.get_world_size()
        self.step += 1
        return loss

#----------------------------------------------------------------------------
# Learning rate decay schedule used in the paper "Analyzing and Improving
# the Training Dynamics of Diffusion Models".

def learning_rate_schedule(cur_nimg, batch_size, ref_lr=100e-4, ref_batches=70e3, rampup_Mimg=10):
    lr = ref_lr
    if ref_batches > 0:
        lr /= np.sqrt(max(cur_nimg / (ref_batches * batch_size), 1))
    if rampup_Mimg > 0:
        lr *= min(cur_nimg / (rampup_Mimg * 1e6), 1)
    return lr

#----------------------------------------------------------------------------
# Main training loop.

def training_loop(
    dataset_kwargs      = dict(class_name='training.dataset.ImageFolderDataset', path=None),
    encoder_kwargs      = dict(class_name='training.encoders.StabilityVAEEncoder'),
    data_loader_kwargs  = dict(class_name='torch.utils.data.DataLoader', pin_memory=True, num_workers=2, prefetch_factor=2),
    network_kwargs      = dict(class_name='training.networks_edm2.Precond'),
    loss_kwargs         = dict(class_name='training.training_loop.EDM2Loss'),
    optimizer_kwargs    = dict(class_name='torch.optim.Adam', betas=(0.9, 0.99)),
    lr_kwargs           = dict(func_name='training.training_loop.learning_rate_schedule'),
    ema_kwargs          = dict(class_name='training.phema.PowerFunctionEMA'),

    run_dir             = '.',      # Output directory.
    seed                = 0,        # Global random seed.
    batch_size          = 2048,     # Total batch size for one training iteration.
    batch_gpu           = None,     # Limit batch size per GPU. None = no limit.
    total_nimg          = 8<<30,    # Train for a total of N training images.
    slice_nimg          = None,     # Train for a maximum of N training images in one invocation. None = no limit.
    status_nimg         = 128<<10,  # Report status every N training images. None = disable.
    snapshot_nimg       = 8<<20,    # Save network snapshot every N training images. None = disable.
    checkpoint_nimg     = 128<<20,  # Save state checkpoint every N training images. None = disable.

    loss_scaling        = 1,        # Loss scaling factor for reducing FP16 under/overflows.
    force_finite        = True,     # Get rid of NaN/Inf gradients before feeding them to the optimizer.
    cudnn_benchmark     = True,     # Enable torch.backends.cudnn.benchmark?
    device              = torch.device('cuda'),
    init_from           = None,     # Training-state .pt whose net weights initialize a fresh fine-tune run.
    lr_offset_nimg      = 0,        # Evaluate LR schedule at cur_nimg + lr_offset_nimg.
    lr_mult             = 1.0,      # Constant multiplier on the learning rate.
):
    # Initialize.
    prev_status_time = time.time()
    misc.set_random_seed(seed, dist.get_rank())
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    # Validate batch size.
    batch_gpu_total = batch_size // dist.get_world_size()
    if batch_gpu is None or batch_gpu > batch_gpu_total:
        batch_gpu = batch_gpu_total
    num_accumulation_rounds = batch_gpu_total // batch_gpu
    assert batch_size == batch_gpu * num_accumulation_rounds * dist.get_world_size()
    assert total_nimg % batch_size == 0
    assert slice_nimg is None or slice_nimg % batch_size == 0
    assert status_nimg is None or status_nimg % batch_size == 0
    assert snapshot_nimg is None or (snapshot_nimg % batch_size == 0 and snapshot_nimg % 1024 == 0)
    assert checkpoint_nimg is None or (checkpoint_nimg % batch_size == 0 and checkpoint_nimg % 1024 == 0)

    # Setup dataset, encoder, and network.
    dist.print0('Loading dataset...')
    dataset_obj = dnnlib.util.construct_class_by_name(**dataset_kwargs)
    ref_image, ref_label = dataset_obj[0]
    dist.print0('Setting up encoder...')
    encoder = dnnlib.util.construct_class_by_name(**encoder_kwargs)
    ref_image = encoder.encode_latents(torch.as_tensor(ref_image).to(device).unsqueeze(0))
    dist.print0('Constructing network...')
    interface_kwargs = dict(img_resolution=ref_image.shape[-1], img_channels=ref_image.shape[1], label_dim=ref_label.shape[-1])
    net = dnnlib.util.construct_class_by_name(**network_kwargs, **interface_kwargs)
    net.train().requires_grad_(True).to(device)
    if init_from is not None and not any(re.fullmatch(r'training-state-(\d+).pt', e.name) for e in os.scandir(run_dir)):
        dist.print0(f'Initializing network from {init_from}')
        sd = torch.load(init_from, map_location='cpu', weights_only=False)['net']
        net.load_state_dict(sd, strict=True)
        del sd

    # Print network summary.
    if dist.get_rank() == 0:
        misc.print_module_summary(net, [
            torch.zeros([batch_gpu, net.img_channels, net.img_resolution, net.img_resolution], device=device),
            torch.ones([batch_gpu], device=device),
            torch.zeros([batch_gpu, net.label_dim], device=device),
        ], max_nesting=2)

    # Setup training state.
    dist.print0('Setting up training state...')
    state = dnnlib.EasyDict(cur_nimg=0, total_elapsed_time=0)
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device])
    loss_fn = dnnlib.util.construct_class_by_name(**loss_kwargs)
    optimizer = dnnlib.util.construct_class_by_name(params=net.parameters(), **optimizer_kwargs)
    ema = dnnlib.util.construct_class_by_name(net=net, **ema_kwargs) if ema_kwargs is not None else None

    # Load previous checkpoint and decide how long to train.
    checkpoint = dist.CheckpointIO(state=state, net=net, loss_fn=loss_fn, optimizer=optimizer, ema=ema)
    checkpoint.load_latest(run_dir)
    if hasattr(loss_fn, 'attach'):
        akw = dict(net=net, dataset_obj=dataset_obj, device=device)
        if 'ema' in inspect.signature(loss_fn.attach).parameters:
            akw['ema'] = ema
        loss_fn.attach(**akw)
    stop_at_nimg = total_nimg
    if slice_nimg is not None:
        granularity = checkpoint_nimg if checkpoint_nimg is not None else snapshot_nimg if snapshot_nimg is not None else batch_size
        slice_end_nimg = (state.cur_nimg + slice_nimg) // granularity * granularity # round down
        stop_at_nimg = min(stop_at_nimg, slice_end_nimg)
    assert stop_at_nimg > state.cur_nimg
    dist.print0(f'Training from {state.cur_nimg // 1000} kimg to {stop_at_nimg // 1000} kimg:')
    dist.print0()

    # Main training loop.
    dataset_sampler = misc.InfiniteSampler(dataset=dataset_obj, rank=dist.get_rank(), num_replicas=dist.get_world_size(), seed=seed, start_idx=state.cur_nimg)
    dataset_iterator = iter(dnnlib.util.construct_class_by_name(dataset=dataset_obj, sampler=dataset_sampler, batch_size=batch_gpu, **data_loader_kwargs))
    prev_status_nimg = state.cur_nimg
    cumulative_training_time = 0
    start_nimg = state.cur_nimg
    stats_jsonl = None
    while True:
        done = (state.cur_nimg >= stop_at_nimg)

        # Report status.
        if status_nimg is not None and (done or state.cur_nimg % status_nimg == 0) and (state.cur_nimg != start_nimg or start_nimg == 0):
            cur_time = time.time()
            state.total_elapsed_time += cur_time - prev_status_time
            cur_process = psutil.Process(os.getpid())
            cpu_memory_usage = sum(p.memory_info().rss for p in [cur_process] + cur_process.children(recursive=True))
            dist.print0(' '.join(['Status:',
                'kimg',         f"{training_stats.report0('Progress/kimg',                              state.cur_nimg / 1e3):<9.1f}",
                'time',         f"{dnnlib.util.format_time(training_stats.report0('Timing/total_sec',   state.total_elapsed_time)):<12s}",
                'sec/tick',     f"{training_stats.report0('Timing/sec_per_tick',                        cur_time - prev_status_time):<8.2f}",
                'sec/kimg',     f"{training_stats.report0('Timing/sec_per_kimg',                        cumulative_training_time / max(state.cur_nimg - prev_status_nimg, 1) * 1e3):<7.3f}",
                'maintenance',  f"{training_stats.report0('Timing/maintenance_sec',                     cur_time - prev_status_time - cumulative_training_time):<7.2f}",
                'cpumem',       f"{training_stats.report0('Resources/cpu_mem_gb',                       cpu_memory_usage / 2**30):<6.2f}",
                'gpumem',       f"{training_stats.report0('Resources/peak_gpu_mem_gb',                  torch.cuda.max_memory_allocated(device) / 2**30):<6.2f}",
                'reserved',     f"{training_stats.report0('Resources/peak_gpu_mem_reserved_gb',         torch.cuda.max_memory_reserved(device) / 2**30):<6.2f}",
            ]))
            cumulative_training_time = 0
            prev_status_nimg = state.cur_nimg
            prev_status_time = cur_time
            torch.cuda.reset_peak_memory_stats()

            # Flush training stats.
            training_stats.default_collector.update()
            if dist.get_rank() == 0:
                if stats_jsonl is None:
                    stats_jsonl = open(os.path.join(run_dir, 'stats.jsonl'), 'at')
                fmt = {'Progress/tick': '%.0f', 'Progress/kimg': '%.3f', 'timestamp': '%.3f'}
                items = [(name, value.mean) for name, value in training_stats.default_collector.as_dict().items()] + [('timestamp', time.time())]
                items = [f'"{name}": ' + (fmt.get(name, '%g') % value if np.isfinite(value) else 'NaN') for name, value in items]
                stats_jsonl.write('{' + ', '.join(items) + '}\n')
                stats_jsonl.flush()

            # Update progress and check for abort.
            dist.update_progress(state.cur_nimg // 1000, stop_at_nimg // 1000)
            deadline = float(os.environ.get('EDM2_DEADLINE', '0') or '0')
            if deadline > 0 and time.time() >= deadline:
                dist.request_suspend()
            if state.cur_nimg == stop_at_nimg and state.cur_nimg < total_nimg:
                dist.request_suspend()
            if dist.should_stop() or dist.should_suspend():
                done = True

        # Save network snapshot.
        if snapshot_nimg is not None and state.cur_nimg % snapshot_nimg == 0 and (state.cur_nimg != start_nimg or start_nimg == 0) and dist.get_rank() == 0:
            ema_list = ema.get() if ema is not None else optimizer.get_ema(net) if hasattr(optimizer, 'get_ema') else net
            ema_list = ema_list if isinstance(ema_list, list) else [(ema_list, '')]
            for ema_net, ema_suffix in ema_list:
                data = dnnlib.EasyDict(encoder=encoder, dataset_kwargs=dataset_kwargs, loss_fn=loss_fn)
                data.ema = copy.deepcopy(ema_net).cpu().eval().requires_grad_(False).to(torch.float16)
                fname = f'network-snapshot-{state.cur_nimg//1000:07d}{ema_suffix}.pkl'
                dist.print0(f'Saving {fname} ... ', end='', flush=True)
                # [edm2_nested patch] Write atomically (tmp file + rename).
                fpath = os.path.join(run_dir, fname)
                with open(fpath + '.tmp', 'wb') as f:
                    pickle.dump(data, f)
                os.replace(fpath + '.tmp', fpath)
                dist.print0('done')
                del data # conserve memory

        # Save state checkpoint.
        if checkpoint_nimg is not None and (done or state.cur_nimg % checkpoint_nimg == 0) and state.cur_nimg != start_nimg:
            checkpoint.save(os.path.join(run_dir, f'training-state-{state.cur_nimg//1000:07d}.pt'))
            misc.check_ddp_consistency(net)

        # Done?
        if done:
            break

        # Evaluate loss and accumulate gradients.
        batch_start_time = time.time()
        misc.set_random_seed(seed, dist.get_rank(), state.cur_nimg)
        optimizer.zero_grad(set_to_none=True)
        for round_idx in range(num_accumulation_rounds):
            with misc.ddp_sync(ddp, (round_idx == num_accumulation_rounds - 1)):
                images, labels = next(dataset_iterator)
                images = encoder.encode_latents(images.to(device))
                loss = loss_fn(net=ddp, images=images, labels=labels.to(device))
                training_stats.report('Loss/loss', loss)
                loss.sum().mul(loss_scaling / batch_gpu_total).backward()

        # Run optimizer and update weights.
        lr = dnnlib.util.call_func_by_name(cur_nimg=state.cur_nimg + lr_offset_nimg, batch_size=batch_size, **lr_kwargs) * lr_mult
        training_stats.report('Loss/learning_rate', lr)
        for g in optimizer.param_groups:
            g['lr'] = lr
        if force_finite:
            for param in net.parameters():
                if param.grad is not None:
                    torch.nan_to_num(param.grad, nan=0, posinf=0, neginf=0, out=param.grad)
        optimizer.step()

        # Update EMA and training state.
        state.cur_nimg += batch_size
        if ema is not None:
            ema.update(cur_nimg=state.cur_nimg, batch_size=batch_size)
        cumulative_training_time += time.time() - batch_start_time

#----------------------------------------------------------------------------
