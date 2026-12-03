"""Perfect-info teacher trainer (pi4): PPO + magnet KL + Expected SARSA over
Pi4Env rows (oak.rl.pi4_env) and Pi4Net (oak.nn.pi4).

    python -m oak.rl.train_pi4 --run runs/pi4 [--key value ...] TEAM_FILE ...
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

from oak.eval import agents as eval_agents
from oak.nn import pi4 as pi4net
from oak.nn.causal.policy import CHOICES
from oak.rl import metrics, teams
from oak.rl.buffer import returns_and_advantages, sarsa_targets
from oak.rl.fast import AsyncActor, Envs, NumpyBuffer, PI4_COLUMNS, sample_q
from oak.rl.pi4_env import Pi4Env
from oak.rl.train_causal import (
    code_version,
    cpu_seconds,
    latest_checkpoint,
    magnet,
    peak_gb,
    power_schedule,
    rss_peak_gb,
    start_gpu_log,
)


@dataclass
class Config:
    run: str = "runs/pi4"
    teams: list = field(default_factory=list)
    size: str = "pi4"
    # env
    battles: int = 8192
    threads: int = 8
    torch_threads: int = 4
    seed: int = 1
    max_turns: int = 300
    at_cap: str = "draw"  # "draw" or "drop"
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
    adv_filt_rate: float = 0.5
    adv_filt_thresh: float = 0.01
    ema_decay: float = 0.98
    magnet: str = "attack_switch"
    anchors: list = field(default_factory=lambda: ["random", "maxdamage"])
    eval_every: int = 25
    eval_battles: int = 512
    save_every: int = 25
    resume: str = ""
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = True
    gpu_log: float = 2.0
    # speed options (oak.rl.fast)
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
    # Expected SARSA
    expected_sarsa: bool = False
    q_coef: float = 1.0
    sarsa_adv: float = 0.0


def pi4_logits(net, x, with_q=False):
    """pi4 forward on a dict of inputs: (logits [R, 2, CHOICES], value [R, 3], Q or None)."""
    out = net(x["state"], x["request"], x["choices"], x["n"], with_q=with_q)
    return out[1], out[0], (out[2] if with_q else None)


@dataclass
class Data:
    """Finished trajectories of decisions (row, player), each contiguous."""

    row: np.ndarray
    player: np.ndarray
    side: np.ndarray
    n: np.ndarray
    choices: np.ndarray
    logp: np.ndarray
    pick: np.ndarray
    value: np.ndarray
    start: np.ndarray
    length: np.ndarray
    reward: np.ndarray
    rows: dict
    truncated: np.ndarray = None
    q_exp: np.ndarray = None
    q_pick: np.ndarray = None
    searched: np.ndarray = None
    post: np.ndarray = None
    swdl: np.ndarray = None


class Actor:
    """Eager pi4 actor: one forward per row."""

    def __init__(self, net, device, amp, q=False):
        self.net, self.dev, self.amp, self.q = net, torch.device(device), amp, q

    @torch.no_grad()
    def act(self, obs):
        d = self.dev
        x = {k: torch.from_numpy(obs[k]).to(d) for k in PI4_COLUMNS}
        with torch.autocast(
            d.type, torch.bfloat16, enabled=self.amp and d.type == "cuda"
        ):
            logits, value, q = pi4_logits(self.net, x, self.q)
        logp = torch.log_softmax(logits.float(), -1)
        pick = torch.multinomial(logp.exp().view(-1, CHOICES), 1).view(-1, 2)
        extra = None
        if q is not None:
            extra = {
                k: v.cpu().numpy()
                for k, v in zip(("q_exp", "q_pick"), sample_q(logp, pick, q))
            }
        return (
            pick.to(torch.uint8).cpu().numpy(),
            logp.cpu().numpy().astype(np.float32),
            value.float().cpu().numpy(),
            extra,
        )


class Learner:
    def __init__(self, cfg: Config):
        if not pi4net.is_pi4(cfg.size):
            raise ValueError(
                f"train_pi4 requires a pi4 size ({list(pi4net.SIZES)}), got {cfg.size!r}"
            )
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        self.net = pi4net.make_net(cfg.size).to(self.dev)
        self.ema = pi4net.make_net(cfg.size).to(self.dev).eval()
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

    def schedule_step(self):
        c = self.cfg
        return (
            self.decisions / c.schedule_decisions
            if c.schedule_decisions > 0
            else self.it
        )

    def train(self, data: Data, rng):
        cfg, dev = self.cfg, self.dev
        t0 = time.perf_counter()
        gd = dev if cfg.gae == "gpu" else torch.device("cpu")
        ret, adv = returns_and_advantages(data, cfg.td_lambda, cfg.gae_lambda, gd)
        q_target, q_stats = None, {}
        if cfg.expected_sarsa:
            q_target, q_adv = sarsa_targets(data)
            q_adv = q_adv.to(adv.device)
            q_stats = dict(
                adv_gae_std=float(adv.std()),
                adv_q_std=float(q_adv.std()),
                adv_q_gae_corr=float(
                    torch.corrcoef(torch.stack([adv.float(), q_adv]))[0, 1]
                ),
            )
            if cfg.sarsa_adv:
                adv = (1 - cfg.sarsa_adv) * adv + cfg.sarsa_adv * q_adv
        threshold = max(
            (
                float(adv.abs().quantile(cfg.adv_filt_rate))
                if len(adv) < 2**24
                else float(
                    adv.abs()[torch.randperm(len(adv), device=gd)[: 2**24]].quantile(
                        cfg.adv_filt_rate
                    )
                )
            ),
            cfg.adv_filt_thresh,
        )
        keep = (adv.abs() >= threshold).cpu().numpy()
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
            decisions=len(adv),
            kept=int(keep.sum()),
            **q_stats,
        )
        ta = time.perf_counter()
        if cfg.stats_every <= 1 or self.it % cfg.stats_every == 0:
            stats.update(metrics.data_stats(data, ret.cpu(), adv.cpu()))
        tb = time.perf_counter()
        T = lambda a, dt=None: torch.as_tensor(
            np.ascontiguousarray(a), device=dev, dtype=dt
        )
        rows = {k: T(v) for k, v in data.rows.items()}
        dd = dict(
            row=T(data.row),
            side=T(data.side),
            n=T(data.n),
            choices=T(data.choices),
            logp=T(data.logp, torch.float),
            pick=T(data.pick, torch.long),
            ret=ret.to(dev),
            adv=adv.to(dev),
        )
        if q_target is not None:
            dd.update(q_target=q_target.to(dev))
        params = [p.detach() for p in self.net.parameters()]
        before = [p.clone() for p in params]
        sums, steps = {}, 0
        self.net.train()
        t1 = time.perf_counter()
        ids = rng.permutation(np.flatnonzero(keep))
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
            self.optim.zero_grad(set_to_none=True)
            for m in micros:
                loss, out = self.loss_fn(
                    rows, dd, torch.from_numpy(m).to(dev), temperature
                )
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
        self.decisions += len(data.n)
        with torch.no_grad():
            ema = list(self.ema.parameters())
            torch._foreach_mul_(ema, cfg.ema_decay)
            torch._foreach_add_(ema, params, alpha=1 - cfg.ema_decay)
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

    def loss(self, rows, dd, idx, temperature):
        cfg, dev = self.cfg, self.dev
        r, side = dd["row"][idx], dd["side"][idx]
        K = len(idx)
        k = torch.arange(K, device=dev)
        with torch.autocast(
            dev.type, torch.bfloat16, enabled=cfg.amp and dev.type == "cuda"
        ):
            both, value, q = pi4_logits(
                self.net, {c: rows[c][r] for c in PI4_COLUMNS}, "q_target" in dd
            )
            side_logits = both[k, side]
        value = value.float()
        value = torch.where(side[:, None] == 1, value.flip(-1), value)
        n = dd["n"][idx]
        legal = torch.arange(CHOICES, device=dev)[None] < n[:, None]
        logits = side_logits.float().masked_fill(~legal, -1e9)
        logp = torch.log_softmax(logits, -1)
        p = logp.exp() * legal
        old = dd["logp"][idx].clamp(min=-1e9).masked_fill(~legal, -1e9)
        a, A, R = dd["pick"][idx][:, None], dd["adv"][idx], dd["ret"][idx]
        ratio = torch.exp(logp.gather(1, a)[:, 0] - old.gather(1, a)[:, 0])
        clipped = torch.clamp(ratio, 1 - cfg.clip_range, 1 + cfg.clip_range)
        policy_loss = -torch.min(A * ratio, A * clipped).mean()
        kl_data = (p * (logp - old)).sum(-1).mean()
        kl_magnet = (
            (p * (logp - magnet(dd["choices"][idx], legal, cfg.magnet))).sum(-1).mean()
        )
        value_loss = -(R * torch.log_softmax(value, -1)).sum(-1).mean()
        loss = (
            cfg.policy_coef * policy_loss
            + temperature * kl_magnet
            + cfg.vf_coef * value_loss
            + cfg.kl_coef * kl_data
        )
        extra = {}
        if q is not None:
            qa = q[k, side].float().gather(1, a[..., None].expand(-1, -1, 3))[:, 0]
            extra["q_loss"] = (
                -(dd["q_target"][idx] * torch.log_softmax(qa, -1)).sum(-1).mean()
            )
            loss = loss + cfg.q_coef * extra["q_loss"]
        ent = -(p * logp).sum(-1)
        y = logits.detach().masked_fill(~legal, 0)
        y = (y - y.sum(-1, keepdim=True) / n[:, None].float()).masked_fill(~legal, 0)
        return loss, {
            k: v.detach()
            for k, v in dict(
                loss=loss,
                policy_loss=policy_loss,
                value_loss=value_loss,
                kl_data=kl_data,
                kl_magnet=kl_magnet,
                entropy=ent.mean(),
                entropy_norm_learner=(ent / torch.log(n.float())).mean(),
                clip_frac=((ratio - 1).abs() > cfg.clip_range).float().mean(),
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
        torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)

    def load(self, ck):
        if ck["config"]["size"] != self.cfg.size:
            raise ValueError(
                f"checkpoint is size {ck['config']['size']!r}, not {self.cfg.size!r}"
            )
        self.net.load_state_dict(ck["net"])
        self.ema.load_state_dict(ck["ema"])
        self.optim.load_state_dict(ck["optim"])
        self.it, self.decisions = ck["it"], ck["decisions"]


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
    if cfg.actor not in ("eager", "async", "graphs"):
        raise ValueError(f"--actor {cfg.actor!r}: eager, async or graphs")
    if cfg.actor_compile and cfg.actor == "eager":
        raise ValueError("--actor_compile needs --actor async or graphs")
    if cfg.pingpong and cfg.actor == "eager":
        raise ValueError("--pingpong needs --actor async or graphs")
    if cfg.actor == "graphs" and not cfg.device.startswith("cuda"):
        raise ValueError("--actor graphs needs CUDA")
    if cfg.torch_threads > 0:
        torch.set_num_threads(cfg.torch_threads)
    if cfg.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    os.makedirs(cfg.run, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    def env_factory(battles, seed=cfg.seed):
        return Pi4Env(
            battles, seed, teams=cfg.teams, max_turns=cfg.max_turns, threads=cfg.threads
        )

    learner = Learner(cfg)
    print(
        f"{sum(p.numel() for p in learner.net.parameters()) / 1e3:.1f}k params on {cfg.device}",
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
    env = Envs(envs, sizes) if cfg.pingpong else envs[0]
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
        actor_net = pi4net.make_net(cfg.size).to(learner.dev).eval()
        actor_net.load_state_dict(learner.net.state_dict())
        for p in actor_net.parameters():
            p.requires_grad_(False)
    if cfg.actor == "eager":
        actor = Actor(actor_net, cfg.device, cfg.amp, cfg.expected_sarsa)
    else:
        actor = AsyncActor(
            actor_net,
            cfg.device,
            cfg.amp,
            capacity=max(sizes),
            slots=len(sizes),
            graphs=cfg.actor == "graphs",
            compile=cfg.actor_compile,
            inputs=PI4_COLUMNS,
            logits=lambda net, x: pi4_logits(net, x, cfg.expected_sarsa),
            q=cfg.expected_sarsa,
        )
    buffer = NumpyBuffer(cfg.at_cap, cfg.take_gather, PI4_COLUMNS)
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
        rows = decisions = 0
        net_s = env_s = 0.0
        if not cfg.overlap:
            learner.net.eval()
        obs = state["obs"]
        while handles is None and buffer.games() < cfg.games_per_iter:
            ta = time.perf_counter()
            picks, logp, value, qx = actor.act(obs)
            tb = time.perf_counter()
            buffer.add(obs, picks, logp, value, qx)
            rows += len(picks)
            decisions += int((obs["n"] >= 2).sum())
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
                picks, logp, value, qx = actor.collect(handles[i])
                tb = time.perf_counter()
                o = obs_list[i]
                buffer.add(o, picks, logp, value, qx)
                rows += len(picks)
                decisions += int((o["n"] >= 2).sum())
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
            act_decisions=decisions,
            rows_per_s=rows / (t1 - t0),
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
            ours = eval_agents.Pi4Agent(net, cfg.device, cfg.amp)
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
            c = pi4net.make_net(cfg.size).to(learner.dev).eval()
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
            mean_length=float(data.length.mean()),
            ties=float((r == 0).mean()),
            capped_rate=d_env["capped"] / max(1, d_env["games"]),
            forced_frac=d_env["forced"] / max(1, d_env["forced"] + act["act_rows"]),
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
        if learner.it % cfg.eval_every == 0:
            if eval_pool is not None:
                eval_start(learner.it)
            else:
                stats.update(
                    run_evals(
                        learner.it, (("eval", learner.ema), ("eval_net", learner.net))
                    )
                )
        t4 = time.perf_counter()
        if learner.it % cfg.save_every == 0:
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
            games_per_s=stats["games"] / (t5 - t_start),
            cpu_cores=(cpu_seconds() - cpu0) / (t5 - t_start),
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
