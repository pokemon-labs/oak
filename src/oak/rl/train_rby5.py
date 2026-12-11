"""Stateless bidirectional Gen 1 self-play trainer (rby5, docs/rby5-spec.md):
PPO + reverse KL + annealed magnet KL + 3-class TD(lambda) value + 1-logit
Expected SARSA Q-head over `Rby5SelfPlay` and `Rby5Net`.

    python -m oak.rl.train_rby5 --run runs/rby5a [--key value ...] TEAM_FILE ...
"""

import argparse
import concurrent.futures
import contextlib
import dataclasses
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from oak import env as oak_env
from oak.eval import agents as eval_agents
from oak.nn import rby5 as rby5net
from oak.rl import metrics, teams
from oak.rl.buffer import returns_and_advantages
from oak.rl.rby5_fast import (
    AT_CAP,
    FlatBuffer,
    Rby5Actor,
    Rby5AsyncActor,
    Rby5Data,
    Rby5Envs,
)
from oak.rl.train_causal import (
    code_version,
    cpu_seconds,
    latest_checkpoint,
    peak_gb,
    power_schedule,
    rss_peak_gb,
    start_gpu_log,
)


@dataclass
class Config:
    run: str = "runs/rby5"
    teams: list = field(default_factory=list)
    size: str = "rby5"  # "rby5" (512x6), "rby5_alt" (384x8), "rby5_tiny" (64x2)
    # env
    battles: int = 4096
    shards: int = 64
    threads: int = 8
    torch_threads: int = 4
    seed: int = 1
    max_turns: int = 300
    at_cap: str = "draw"  # "draw", "drop", or "bootstrap"
    # Exp3
    team_gamma: float = 0.5
    team_gamma_floor: float = 0.01
    team_gamma_tau: float = 0.0
    team_gamma_decay: float = 0.5
    team_eta: float = 1e-5
    iters: int = 10**9
    # PPO / Ataraxos
    games_per_iter: int = 8192
    minibatch: int = 12288
    microbatch: int = 0
    clip_range: float = 0.2
    td_lambda: float = 0.6
    gae_lambda: float = 0.5
    vf_coef: float = 1.0
    policy_coef: float = 1.0
    kl_coef: float = 0.1
    temperature_coef: float = 0.05
    temperature_decay: float = 0.3
    temperature_ceil: float = 0.1
    temperature_floor: float = 0.005
    lr_coef: float = 0.003
    lr_decay: float = 0.6
    lr_ceil: float = 3e-4
    lr_floor: float = 5e-6
    schedule_decisions: float = 5e6
    weight_decay: float = 0.0
    max_grad_norm: float = 0.267
    adv_filt_mode: str = "abs"  # "abs" (top |adv|), "random", or "q_spread"
    adv_filt_rate: float = 0.5
    adv_filt_thresh: float = 0.01
    adv_filt_floor: float = 0.1  # q_spread: random floor fraction of N
    adv_filt_warmup: int = 15  # q_spread: warmup iterations (uniform random keep)
    ema_decay: float = 0.98
    magnet: str = "attack_switch"  # "attack_switch" or "uniform"
    anchors: list = field(default_factory=lambda: ["random", "maxdamage"])
    eval_every: int = 25
    eval_battles: int = 512
    save_every: int = 25
    resume: str = ""
    init: str = ""
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = True
    gpu_log: float = 2.0
    # speed options (oak.rl.rby5_fast)
    actor: str = "eager"  # "eager", "async", or "graphs"
    actor_compile: bool = False
    pingpong: bool = False
    fused_adam: bool = False
    tf32: bool = False
    gae: str = "cpu"  # "cpu" or "gpu"
    compile_train: str = ""  # "", "default", "reduce-overhead", "max-autotune"
    overlap: bool = False
    eval_async: bool = False
    eval_threads: int = 0
    take_gather: bool = False
    stats_every: int = 1
    # Expected SARSA (scalar 1-logit Q-head)
    expected_sarsa: bool = True
    q_coef: float = 1.0
    sarsa_adv: float = 0.0


class Learner:
    def __init__(self, cfg: Config):
        if not rby5net.is_rby5(cfg.size):
            raise ValueError(
                f"train_rby5 requires an rby5 size ({list(rby5net.SIZES)}), "
                f"got {cfg.size!r}"
            )
        if cfg.adv_filt_mode not in ("abs", "random", "q_spread"):
            raise ValueError(
                f"--adv_filt_mode {cfg.adv_filt_mode!r}: must be 'abs', 'random', or 'q_spread'"
            )
        if not (0.0 <= cfg.adv_filt_rate < 1.0):
            raise ValueError(
                f"--adv_filt_rate {cfg.adv_filt_rate!r}: must be in [0, 1)"
            )
        if cfg.adv_filt_mode == "q_spread":
            if not cfg.expected_sarsa:
                raise ValueError(
                    "--adv_filt_mode 'q_spread' requires --expected_sarsa true"
                )
            r_keep = 1.0 - cfg.adv_filt_rate
            if not (0.0 <= cfg.adv_filt_floor <= r_keep):
                raise ValueError(
                    f"--adv_filt_floor {cfg.adv_filt_floor!r}: must be in [0, {r_keep:.4g}]"
                )
            if cfg.adv_filt_warmup < 0:
                raise ValueError(
                    f"--adv_filt_warmup {cfg.adv_filt_warmup!r}: must be >= 0"
                )
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        self.net = rby5net.make_net(cfg.size, q_head=cfg.expected_sarsa).to(self.dev)
        self.ema = (
            rby5net.make_net(cfg.size, q_head=cfg.expected_sarsa).to(self.dev).eval()
        )
        self.ema.load_state_dict(self.net.state_dict())
        for p in self.ema.parameters():
            p.requires_grad_(False)
        fused = cfg.fused_adam and self.dev.type == "cuda"
        self.optim = torch.optim.AdamW(
            self.net.parameters(),
            lr=cfg.lr_ceil,
            weight_decay=cfg.weight_decay,
            **({"fused": True} if fused else {}),
        )
        self.it = 0
        self.decisions = 0
        self.loss_fn = (
            self.loss
            if not cfg.compile_train
            else torch.compile(
                self.loss,
                mode=None if cfg.compile_train == "default" else cfg.compile_train,
            )
        )

    def schedule_step(self) -> float:
        c = self.cfg
        return (
            self.decisions / c.schedule_decisions
            if c.schedule_decisions > 0
            else self.it
        )

    def train(self, data: Rby5Data, rng) -> dict:
        cfg, dev = self.cfg, self.dev
        N = len(data.value)
        if N == 0:
            raise RuntimeError("no decisions collected in iteration")
        t0 = time.perf_counter()
        gd = dev if cfg.gae == "gpu" else torch.device("cpu")
        ret, adv = returns_and_advantages(data, cfg.td_lambda, cfg.gae_lambda, gd)
        q_target, q_stats = None, {}
        if cfg.expected_sarsa:
            q_target, q_adv = rby5net.sarsa_targets_scalar(
                torch.as_tensor(data.q_exp, device=gd, dtype=torch.float32),
                torch.as_tensor(data.q_pick, device=gd, dtype=torch.float32),
                torch.as_tensor(data.start, device=gd, dtype=torch.long),
                torch.as_tensor(data.length, device=gd, dtype=torch.long),
                torch.as_tensor(data.reward, device=gd, dtype=torch.float32),
                torch.as_tensor(data.truncated, device=gd, dtype=torch.bool),
            )
            corr = (
                float(torch.corrcoef(torch.stack([adv.float(), q_adv]))[0, 1])
                if len(adv) > 1
                else float("nan")
            )
            q_stats = dict(
                adv_gae_std=float(adv.std()),
                adv_q_std=float(q_adv.std()),
                adv_q_gae_corr=corr,
            )
            if data.q_spread is not None:
                qs = np.asarray(data.q_spread, dtype=np.float64)
                q_stats["q_spread_mean"] = float(qs.mean())
                q_stats["q_spread_std"] = float(qs.std())
            if cfg.sarsa_adv:
                adv = (1.0 - cfg.sarsa_adv) * adv + cfg.sarsa_adv * q_adv
        if cfg.adv_filt_mode == "random":
            threshold = 0.0
            n_keep = max(1, int(round(N * (1.0 - cfg.adv_filt_rate))))
            ids = rng.permutation(N)[:n_keep]
        elif cfg.adv_filt_mode == "q_spread":
            r_keep = 1.0 - cfg.adv_filt_rate
            n_keep = max(1, int(round(N * r_keep)))
            if self.it < cfg.adv_filt_warmup:
                threshold = 0.0
                ids = rng.permutation(N)[:n_keep]
            else:
                s = np.asarray(data.q_spread, dtype=np.float32)
                n_top = min(
                    n_keep, max(0, int(round(N * (r_keep - cfg.adv_filt_floor))))
                )
                n_rand = n_keep - n_top
                if n_top == 0:
                    threshold = 0.0
                    ids = rng.permutation(N)[:n_keep]
                elif n_top >= N:
                    threshold = float(s.min())
                    ids = rng.permutation(N)
                else:
                    perm = rng.permutation(N)
                    part = np.argpartition(s[perm], N - n_top)
                    top_idx = perm[part[N - n_top :]]
                    rest_idx = perm[part[: N - n_top]]
                    threshold = float(s[perm[part[N - n_top]]])
                    if n_rand > 0:
                        rand_idx = rng.choice(rest_idx, size=n_rand, replace=False)
                        ids = np.concatenate([top_idx, rand_idx])
                    else:
                        ids = top_idx.copy()
                    rng.shuffle(ids)
        else:
            threshold = max(
                (
                    float(adv.abs().quantile(cfg.adv_filt_rate))
                    if len(adv) < 2**24
                    else float(
                        adv.abs()[
                            torch.randperm(len(adv), device=gd)[: 2**24]
                        ].quantile(cfg.adv_filt_rate)
                    )
                ),
                cfg.adv_filt_thresh,
            )
            keep = (adv.abs() >= threshold).cpu().numpy()
            ids = rng.permutation(np.flatnonzero(keep))
        step = self.schedule_step()
        lr = power_schedule(cfg.lr_coef, step, cfg.lr_decay, cfg.lr_ceil, cfg.lr_floor)
        temperature = power_schedule(
            cfg.temperature_coef,
            step,
            cfg.temperature_decay,
            cfg.temperature_ceil,
            cfg.temperature_floor,
        )
        for g in self.optim.param_groups:
            g["lr"] = lr
        stats = dict(
            lr=lr,
            temperature=temperature,
            schedule_step=step,
            adv_threshold=threshold,
            decisions=N,
            kept=int(len(ids)),
            **q_stats,
        )
        ta = time.perf_counter()
        if cfg.stats_every <= 1 or self.it % cfg.stats_every == 0:
            stats.update(metrics.data_stats_rby5(data, ret.cpu(), adv.cpu()))
        tb = time.perf_counter()
        T = lambda a, dt=None: torch.as_tensor(
            np.ascontiguousarray(a), device=dev, dtype=dt
        )
        dd = dict(
            u8=T(data.u8, torch.uint8),
            i16=T(data.i16, torch.int16),
            legal=T(data.legal, torch.bool),
            pick=T(data.pick, torch.long),
            safe_logp=T(data.safe_logp, torch.float32),
            ret=ret.to(dev),
            adv=adv.to(dev),
        )
        if q_target is not None:
            dd["q_target"] = q_target.to(dev)
        temp_t = torch.tensor(temperature, device=dev, dtype=torch.float32)

        params = [p.detach() for p in self.net.parameters()]
        before = [p.clone() for p in params]
        sums, steps = {}, 0
        self.net.train()
        t1 = time.perf_counter()
        for s in range(0, len(ids), cfg.minibatch):
            group = ids[s : s + cfg.minibatch]
            micros = (
                [group]
                if cfg.microbatch <= 0
                else [
                    group[k : k + cfg.microbatch]
                    for k in range(0, len(group), cfg.microbatch)
                ]
            )
            step_size = cfg.microbatch if cfg.microbatch > 0 else cfg.minibatch
            self.optim.zero_grad(set_to_none=True)
            for m in micros:
                fn = self.loss_fn if len(m) == step_size else self.loss
                loss, out = fn(dd, torch.from_numpy(m).to(dev), temp_t)
                (loss * (len(m) / len(group))).backward()
                for k, v in out.items():
                    sums[k] = (
                        torch.maximum(sums[k], v)
                        if k in sums and k.endswith("_max")
                        else sums.get(k, 0.0) + v * len(m) / len(group)
                    )
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.net.parameters(), cfg.max_grad_norm
            )
            self.optim.step()
            for k, v in (
                ("grad_norm", grad_norm),
                ("grad_clipped", (grad_norm > cfg.max_grad_norm).float()),
            ):
                sums[k] = sums.get(k, 0.0) + v
            sums["grad_norm_max"] = (
                torch.maximum(sums["grad_norm_max"], grad_norm)
                if "grad_norm_max" in sums
                else grad_norm
            )
            steps += 1
        self.it += 1
        self.decisions += N
        with torch.no_grad():
            ema = list(self.ema.parameters())
            torch._foreach_mul_(ema, cfg.ema_decay)
            torch._foreach_add_(ema, params, alpha=1.0 - cfg.ema_decay)
            for e, p in zip(self.ema.buffers(), self.net.buffers()):
                e.copy_(p)
            delta = (
                torch.stack(torch._foreach_norm(torch._foreach_sub(params, before)))
                .double()
                .pow(2)
                .sum()
            )
            norm = torch.stack(torch._foreach_norm(before)).double().pow(2).sum()
        t2 = time.perf_counter()
        keys = list(sums)
        *vals, delta, norm = torch.stack(
            [torch.as_tensor(sums[k], device=dev).double() for k in keys]
            + [delta, norm]
        ).tolist()
        stats.update(
            {
                k: v if k.endswith("_max") else v / max(1, steps)
                for k, v in zip(keys, vals)
            },
            grad_steps=steps,
            param_norm=math.sqrt(norm),
            update_ratio=math.sqrt(delta / max(norm, 1e-30)),
            train_prep_s=t1 - t0,
            train_gae_s=ta - t0,
            train_stats_s=tb - ta,
            train_upload_s=t1 - tb,
            train_issue_s=t2 - t1,
            train_wait_s=time.perf_counter() - t2,
        )
        return stats

    def loss(self, dd, idx, temperature):
        cfg, dev = self.cfg, self.dev
        u8 = dd["u8"][idx]
        i16 = dd["i16"][idx]
        legal = dd["legal"][idx]
        a = dd["pick"][idx]
        with_q = "q_target" in dd
        with torch.autocast(
            dev.type, torch.bfloat16, enabled=cfg.amp and dev.type == "cuda"
        ):
            out = self.net(
                u8,
                i16,
                legal,
                with_q=with_q,
                taken_action=a if with_q else None,
            )
        logits = out[0].float()
        value = out[1].float()
        _, safe_logp, p = rby5net.safe_policy_probs(logits, legal)
        old = dd["safe_logp"][idx]
        A = dd["adv"][idx]
        R = dd["ret"][idx]
        a_col = a[:, None]
        ratio = torch.exp(safe_logp.gather(1, a_col)[:, 0] - old.gather(1, a_col)[:, 0])
        clipped = torch.clamp(ratio, 1.0 - cfg.clip_range, 1.0 + cfg.clip_range)
        policy_loss = -torch.min(A * ratio, A * clipped).mean()
        kl_data = (p * (safe_logp - old)).sum(-1).mean()
        kl_magnet = (
            (p * (safe_logp - rby5net.magnet_safe_logp(legal, cfg.magnet)))
            .sum(-1)
            .mean()
        )
        value_loss = -(R * F.log_softmax(value, dim=-1)).sum(-1).mean()
        loss = (
            cfg.policy_coef * policy_loss
            + temperature * kl_magnet
            + cfg.vf_coef * value_loss
            + cfg.kl_coef * kl_data
        )
        extra = {}
        if with_q:
            q_taken = out[2].float()
            q_loss = F.binary_cross_entropy_with_logits(q_taken, dd["q_target"][idx])
            extra["q_loss"] = q_loss
            loss = loss + cfg.q_coef * q_loss
        ent = -(p * safe_logp).sum(-1)
        n = legal.sum(dim=-1).float().clamp(min=2.0)
        y = torch.where(legal, logits.detach(), 0.0)
        y = torch.where(legal, y - y.sum(-1, keepdim=True) / n[:, None], 0.0)
        return loss, {
            k: v.detach()
            for k, v in dict(
                loss=loss,
                policy_loss=policy_loss,
                value_loss=value_loss,
                kl_data=kl_data,
                kl_magnet=kl_magnet,
                entropy=ent.mean(),
                entropy_norm_learner=(ent / torch.log(n)).mean(),
                clip_frac=((ratio - 1.0).abs() > cfg.clip_range).float().mean(),
                ratio_mean=ratio.mean(),
                ratio_max=ratio.max(),
                logit_abs_max=y.abs().max(),
                **extra,
            ).items()
        }

    def save(self, path, exp3=None, rng=None, team_counts=None, pairs=None):
        ck = dict(
            net=self.net.state_dict(),
            ema=self.ema.state_dict(),
            optim=self.optim.state_dict(),
            it=self.it,
            decisions=self.decisions,
            config=dataclasses.asdict(self.cfg),
            exp3=exp3.state() if exp3 is not None else None,
            rng=rng.bit_generator.state if rng is not None else None,
            torch_rng=torch.get_rng_state(),
            cuda_rng=(
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            team_counts=team_counts,
            pairs=pairs.state() if pairs is not None else None,
        )
        tmp = path + ".tmp"
        try:
            torch.save(ck, tmp)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise

    def load(self, ck):
        if ck["config"]["size"] != self.cfg.size:
            raise ValueError(
                f"checkpoint is size {ck['config']['size']!r}, not {self.cfg.size!r}"
            )
        had_q = bool(ck["config"].get("expected_sarsa", True))
        if had_q != self.cfg.expected_sarsa:
            raise ValueError(
                f"checkpoint has expected_sarsa={had_q}, not {self.cfg.expected_sarsa}"
            )
        self.net.load_state_dict(ck["net"])
        self.ema.load_state_dict(ck["ema"])
        self.optim.load_state_dict(ck["optim"])
        self.it, self.decisions = ck["it"], ck.get("decisions", 0)

    def init_from(self, ck):
        """Initialize weights & EMA from a checkpoint at iteration 0 (fresh schedules).

        Allows toggling `expected_sarsa` (missing Q-head starts fresh, extra
        Q-head is dropped, and the optimizer starts fresh in that case).
        """
        size = ck["config"]["size"]
        if size != self.cfg.size:
            raise ValueError(f"checkpoint is size {size!r}, not {self.cfg.size!r}")
        state_net = ck.get("net", ck["ema"])
        state_ema = ck["ema"]
        had_q = any(k.startswith(rby5net.Q_PARAMS) for k in state_ema)
        same = had_q == self.cfg.expected_sarsa
        may_miss = rby5net.Q_PARAMS if not had_q else ()
        may_add = rby5net.Q_PARAMS if had_q else ()
        for net, w in ((self.net, state_net), (self.ema, state_ema)):
            missing, unexpected = net.load_state_dict(w, strict=same)
            if any(not k.startswith(may_add) for k in unexpected) or any(
                not k.startswith(may_miss) for k in missing
            ):
                raise ValueError(
                    f"init_from mismatch: missing {missing}, unexpected {unexpected}"
                )
        if "optim" in ck and same:
            self.optim.load_state_dict(ck["optim"])
        self.it = 0
        self.decisions = 0


def parse(argv) -> Config:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for f in dataclasses.fields(Config):
        default = (
            f.default if f.default is not dataclasses.MISSING else f.default_factory()
        )
        if f.name == "teams":
            ap.add_argument(
                "teams", nargs="*", help="team files (Showdown export or Oak one-line)"
            )
        elif f.name == "anchors":
            ap.add_argument(
                "--anchors",
                type=lambda s: [x for x in s.split(",") if x],
                default=default,
            )
        elif isinstance(default, bool):
            ap.add_argument(
                f"--{f.name}",
                type=lambda s: s.lower() in ("1", "true", "yes"),
                default=default,
            )
        else:
            ap.add_argument(f"--{f.name}", type=type(default), default=default)
    return Config(**vars(ap.parse_args(argv)))


def main(argv=None):
    cfg = parse(argv)
    if cfg.at_cap not in AT_CAP:
        raise ValueError(f"--at_cap {cfg.at_cap!r}: must be one of {AT_CAP}")
    if cfg.actor not in ("eager", "async", "graphs"):
        raise ValueError(f"--actor {cfg.actor!r}: eager, async or graphs")
    if cfg.actor_compile and cfg.actor == "eager":
        raise ValueError("--actor_compile needs --actor async or graphs")
    if cfg.pingpong and cfg.actor == "eager":
        raise ValueError("--pingpong needs --actor async or graphs")
    if cfg.actor == "graphs" and not cfg.device.startswith("cuda"):
        raise ValueError("--actor graphs needs CUDA")
    if cfg.resume and cfg.init:
        raise ValueError("--resume and --init cannot both be set")
    if cfg.torch_threads > 0:
        torch.set_num_threads(cfg.torch_threads)
    if cfg.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    os.makedirs(cfg.run, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    def env_factory(battles, seed=cfg.seed):
        return oak_env.Rby5SelfPlay(
            battles,
            seed,
            teams=list(cfg.teams),
            max_turns=cfg.max_turns,
            shards=cfg.shards,
            threads=cfg.threads,
        )

    learner = Learner(cfg)
    pb = rby5net.param_breakdown(learner.net)
    print(
        f"{cfg.size}: {pb['total'] / 1e6:.2f}M params "
        f"(inputs {pb['inputs'] / 1e6:.2f}M, trunk {pb['trunk'] / 1e6:.2f}M, "
        f"heads {pb['heads'] / 1e6:.2f}M) on {cfg.device}",
        flush=True,
    )
    ck = None
    if cfg.resume:
        path = latest_checkpoint(cfg.run) if cfg.resume == "latest" else cfg.resume
        ck = torch.load(path, map_location=learner.dev, weights_only=False)
        learner.load(ck)
        if ck["rng"] is not None:
            rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        if ck["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        print(f"resumed from {path} at iteration {learner.it}", flush=True)
    elif cfg.init:
        init_ck = torch.load(cfg.init, map_location=learner.dev, weights_only=False)
        learner.init_from(init_ck)
        print(f"initialized from {cfg.init}", flush=True)

    with open(
        os.path.join(
            cfg.run, f"config_resume{learner.it}.json" if ck else "config.json"
        ),
        "w",
    ) as f:
        json.dump({**dataclasses.asdict(cfg), "code": code_version()}, f, indent=1)

    env_seed = (
        cfg.seed
        if ck is None
        else int(np.random.SeedSequence([cfg.seed, learner.it]).generate_state(1)[0])
    )
    sizes = (
        [cfg.battles // 2, cfg.battles - cfg.battles // 2]
        if cfg.pingpong
        else [cfg.battles]
    )
    envs = [env_factory(s, env_seed + 7919 * i) for i, s in enumerate(sizes)]
    env = Rby5Envs(envs, sizes) if cfg.pingpong else envs[0]
    k = len(env.team_probs)
    exp3 = (
        teams.Exp3(
            k,
            cfg.team_gamma,
            cfg.team_eta,
            cfg.team_gamma_floor,
            cfg.team_gamma_tau,
            cfg.team_gamma_decay,
        )
        if cfg.teams
        else None
    )
    counts_before = np.zeros(k, np.int64)
    pairs = teams.Pairs() if exp3 is not None else None
    if ck is not None and exp3 is not None:
        exp3.load(ck["exp3"])
        counts_before = np.asarray(ck["team_counts"], np.int64)
        if ck.get("pairs") is not None:
            pairs.load(ck["pairs"])
    if exp3 is not None:
        env.set_team_weights(exp3.probs())

    def ended(obs):
        if pairs is not None:
            pairs.add(obs["end_team"], obs["end_result"], obs["end_capped"])
        done = (obs["end_capped"] == 0) | (cfg.at_cap == "draw")
        if exp3 is not None and done.any():
            exp3.update(
                obs["end_team"][done], obs["end_prob"][done], obs["end_result"][done]
            )
            env.set_team_weights(exp3.probs())

    actor_net = learner.net
    if cfg.overlap:
        actor_net = (
            rby5net.make_net(cfg.size, q_head=cfg.expected_sarsa).to(learner.dev).eval()
        )
        actor_net.load_state_dict(learner.net.state_dict())
        for p in actor_net.parameters():
            p.requires_grad_(False)
    if cfg.actor == "eager":
        actor = Rby5Actor(actor_net, cfg.device, cfg.amp, q=cfg.expected_sarsa)
    else:
        actor = Rby5AsyncActor(
            actor_net,
            cfg.device,
            cfg.amp,
            capacity=2 * max(sizes),
            slots=len(sizes),
            graphs=cfg.actor == "graphs",
            compile=cfg.actor_compile,
            q=cfg.expected_sarsa,
        )
    buffer = FlatBuffer(cfg.at_cap, cfg.take_gather)
    obs_list = [
        env.shift(i, e.reset()) if cfg.pingpong else e.reset()
        for i, e in enumerate(envs)
    ]
    for o in obs_list:
        ended(o)
    state = dict(obs=obs_list[0], env_before=env.stats)
    handles = (
        [actor.launch(o, i) for i, o in enumerate(obs_list)]
        if cfg.actor != "eager"
        else None
    )
    log = open(os.path.join(cfg.run, "log.jsonl"), "a")
    if ck is not None:
        log.write(json.dumps({"resume": learner.it}) + "\n")
    anchors = {
        a: eval_agents.make_pi4_eval_agent(a, cfg.device, cfg.seed, cfg.amp)
        for a in cfg.anchors
        if "{it}" not in a
    }
    eval_env = lambda it: eval_agents.pi4_eval_env(
        cfg.seed + 10**6 + it, cfg.teams, cfg.max_turns, cfg.eval_threads or cfg.threads
    )
    start_gpu_log(cfg)
    cuda = learner.dev.type == "cuda"

    def collect():
        t0 = time.perf_counter()
        peak_gb(learner.dev)
        rows = 0
        net_s = env_s = 0.0
        if not cfg.overlap:
            learner.net.eval()
        obs = state["obs"]
        while handles is None and buffer.games() < cfg.games_per_iter:
            ta = time.perf_counter()
            picks, safe_logp, value, qx = actor.act(obs)
            tb = time.perf_counter()
            buffer.add(obs, picks, safe_logp, value, qx)
            rows += len(picks)
            tc = time.perf_counter()
            obs = env.step(picks)
            env_s += time.perf_counter() - tc
            net_s += tb - ta
            buffer.end(obs)
            ended(obs)
        state["obs"] = obs
        while handles is not None and buffer.games() < cfg.games_per_iter:
            for i, e in enumerate(envs):
                ta = time.perf_counter()
                picks, safe_logp, value, qx = actor.collect(handles[i])
                tb = time.perf_counter()
                o = obs_list[i]
                buffer.add(o, picks, safe_logp, value, qx)
                rows += len(picks)
                tc = time.perf_counter()
                o = e.step(picks)
                env_s += time.perf_counter() - tc
                net_s += tb - ta
                o = env.shift(i, o) if cfg.pingpong else o
                obs_list[i] = o
                buffer.end(o)
                ended(o)
                handles[i] = actor.launch(o, i)
        t1 = time.perf_counter()
        return dict(
            act_rows=rows,
            act_decisions=rows,
            rows_per_s=rows / max(t1 - t0, 1e-9),
            act_s=t1 - t0,
            act_net_s=net_s,
            act_env_s=env_s,
            act_other_s=t1 - t0 - net_s - env_s,
            **({"act_gb": peak_gb(learner.dev)} if cuda else {}),
        )

    def run_evals(it, nets):
        out = {}
        opps = dict(anchors)
        for a in cfg.anchors:
            if "{it}" in a and os.path.exists(a.format(it=it)):
                opps[a] = eval_agents.make_pi4_eval_agent(
                    a.format(it=it), cfg.device, cfg.seed, cfg.amp
                )
        for prefix, net in nets:
            net.eval()
            ours = eval_agents.Rby5Agent(net, cfg.device, cfg.amp)
            for name, opp in opps.items():
                w, t, l = eval_agents.match_pi4(
                    eval_env(it), ours, opp, cfg.eval_battles
                )
                score = (w + t / 2) / max(1, w + t + l)
                key = f"{prefix}/{os.path.basename(name)}"
                out[key] = score
                out[key + "_wtl"] = [w, t, l]
                out[key + "_ci95"] = list(metrics.wilson(score, w + t + l))
        return out

    def print_evals(stats):
        return "".join(
            f" {k}={v:.3f}"
            for k, v in stats.items()
            if k.startswith("eval") and isinstance(v, float)
        )

    eval_pool = concurrent.futures.ThreadPoolExecutor(1) if cfg.eval_async else None
    eval_job = [None]

    def eval_done(wait):
        job = eval_job[0]
        if job is None or not (wait or job[1].done()):
            return
        it, fut, t = job
        out = fut.result()
        eval_job[0] = None
        log.write(
            json.dumps(
                dict(
                    eval_it=it, eval_s=time.perf_counter() - t, time=time.time(), **out
                )
            )
            + "\n"
        )
        log.flush()
        print(f"eval_it={it}" + print_evals(out), flush=True)

    def eval_start(it):
        eval_done(wait=True)
        nets = []
        for prefix, net in (("eval", learner.ema), ("eval_net", learner.net)):
            c = (
                rby5net.make_net(cfg.size, q_head=cfg.expected_sarsa)
                .to(learner.dev)
                .eval()
            )
            c.load_state_dict(net.state_dict())
            nets.append((prefix, c))
        stream = torch.cuda.Stream() if cuda else None
        if cuda:
            stream.wait_stream(torch.cuda.current_stream())

        def job():
            with torch.cuda.stream(stream) if cuda else contextlib.nullcontext():
                out = run_evals(it, nets)
            if cuda:
                stream.synchronize()
            return out

        eval_job[0] = (it, eval_pool.submit(job), time.perf_counter())

    def finish(stats, data, act, t_start, cpu0):
        env_now = env.stats
        d_env = {key: env_now[key] - state["env_before"][key] for key in env_now}
        state["env_before"] = env_now
        r = data.reward
        stats.update(act)
        stats.update(
            it=learner.it,
            games=len(data.length) // 2,
            mean_length=float(data.length.mean()) if len(data.length) else 0.0,
            ties=float((r == 0).mean()) if len(r) else 0.0,
            capped_rate=d_env["capped"] / max(1, d_env["games"]),
            forced_frac=d_env["forced"]
            / max(1, d_env["forced"] + act["act_decisions"]),
        )
        team_counts = (
            counts_before + np.asarray(env.team_counts, np.int64)
            if exp3 is not None
            else None
        )
        if exp3 is not None:
            stats.update(teams.summary(exp3, team_counts))
        t3 = time.perf_counter()
        if eval_pool is not None:
            eval_done(wait=False)
        if cfg.eval_every > 0 and learner.it % cfg.eval_every == 0:
            if eval_pool is not None:
                eval_start(learner.it)
            else:
                stats.update(
                    run_evals(
                        learner.it, (("eval", learner.ema), ("eval_net", learner.net))
                    )
                )
        t4 = time.perf_counter()
        if cfg.save_every > 0 and learner.it % cfg.save_every == 0:
            learner.save(
                os.path.join(cfg.run, f"ckpt{learner.it}.pt"),
                exp3,
                rng,
                team_counts,
                pairs,
            )
            if exp3 is not None:
                np.savez(
                    os.path.join(cfg.run, f"teams{learner.it}.npz"),
                    log_w=exp3.log_w,
                    p=exp3.probs(),
                    q_avg=exp3.q_avg(),
                    counts=team_counts,
                    names=np.array(env.team_names),
                    **pairs.arrays(),
                )
        t5 = time.perf_counter()
        stats.update(
            eval_s=t4 - t3,
            save_s=t5 - t4,
            iter_s=t5 - t_start,
            time=time.time(),
            games_per_s=stats["games"] / max(t5 - t_start, 1e-9),
            cpu_cores=(cpu_seconds() - cpu0) / max(t5 - t_start, 1e-9),
            rss_peak_gb=rss_peak_gb(),
        )
        log.write(json.dumps(stats) + "\n")
        log.flush()
        keys = (
            "it",
            "games",
            "games_per_s",
            "rows_per_s",
            "act_s",
            "train_s",
            "iter_s",
            "act_gb",
            "train_gb",
            "loss",
            "value_loss",
            "q_loss",
            "value_ev",
            "entropy",
            "entropy_norm",
            "kl_data",
            "clip_frac",
            "grad_clipped",
            "kept",
            "mean_length",
            "ties",
            "teams/gamma",
            "teams/p_eff",
            "teams/nash_eff",
        )
        print(
            " ".join(
                (
                    f"{k}={stats[k]:.4g}"
                    if isinstance(stats.get(k), float)
                    else f"{k}={stats.get(k)}"
                )
                for k in keys
                if k in stats
            )
            + print_evals(stats),
            flush=True,
        )

    if not cfg.overlap:
        while learner.it < cfg.iters:
            t0, cpu0 = time.perf_counter(), cpu_seconds()
            act = collect()
            t1 = time.perf_counter()
            data = buffer.take()
            t_take = time.perf_counter()
            stats = learner.train(data, rng)
            stats.update(
                train_s=time.perf_counter() - t1,
                take_s=t_take - t1,
                **({"train_gb": peak_gb(learner.dev)} if cuda else {}),
            )
            finish(stats, data, act, t0, cpu0)
    else:
        pool = concurrent.futures.ThreadPoolExecutor(1)
        learn_stream = torch.cuda.Stream() if cuda else None
        params = [p.detach() for p in learner.net.parameters()] + list(
            learner.net.buffers()
        )
        actor_params = [p.detach() for p in actor_net.parameters()] + list(
            actor_net.buffers()
        )

        def train_job(data):
            if cuda:
                learn_stream.wait_stream(torch.cuda.current_stream())
            t = time.perf_counter()
            with torch.cuda.stream(learn_stream) if cuda else contextlib.nullcontext():
                stats = learner.train(data, rng)
            if cuda:
                learn_stream.synchronize()
            stats.update(train_s=time.perf_counter() - t)
            return stats

        submitted = learner.it
        pending = None
        while submitted < cfg.iters or pending is not None:
            t0, cpu0 = time.perf_counter(), cpu_seconds()
            nxt = None
            if submitted < cfg.iters:
                act = collect()
                tk = time.perf_counter()
                nxt = (buffer.take(), dict(act, take_s=time.perf_counter() - tk))
            if pending is not None:
                fut, data, act_prev = pending
                tw = time.perf_counter()
                stats = fut.result()
                stats.update(overlap_wait_s=time.perf_counter() - tw)
                if cuda:
                    torch.cuda.current_stream().wait_stream(learn_stream)
                with torch.no_grad():
                    torch._foreach_copy_(actor_params, params)
                finish(stats, data, act_prev, t0, cpu0)
                pending = None
            if nxt is not None:
                pending = (pool.submit(train_job, nxt[0]), nxt[0], nxt[1])
                submitted += 1
        pool.shutdown()
    if eval_pool is not None:
        eval_done(wait=True)
        eval_pool.shutdown()


if __name__ == "__main__":
    main()
