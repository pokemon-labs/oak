"""Contrived-position counterfactual probe suite for `rby5` (docs/eval-probes.md).

Encodes every position through `oak_env.rby5_encode_probe` so `features.h`
damage/KO/speed scalars stay 100% consistent with every counterfactual edit.

    python -m oak.eval.probes_rby5 CKPT [--weights ema] [--device cuda]
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from oak import env as oak_env
from oak.nn import rby5 as rby5net

# Verified Gen 1 libpkmn IDs (cpp/include/libpkmn/data/{species,moves,status}.h)
SP_ALAKAZAM = 65
SP_GOLEM = 76
SP_EXEGGUTOR = 103
SP_RHYDON = 112
SP_CHANSEY = 113
SP_STARMIE = 121
SP_TAUROS = 128
SP_SNORLAX = 143
SP_ZAPDOS = 145
SP_DRAGONITE = 149

MV_BODY_SLAM = 34
MV_WRAP = 35
MV_SURF = 57
MV_ICE_BEAM = 58
MV_BLIZZARD = 59
MV_HYPER_BEAM = 63
MV_COUNTER = 68
MV_SEISMIC_TOSS = 69
MV_STUN_SPORE = 78
MV_SLEEP_POWDER = 79
MV_THUNDERBOLT = 85
MV_THUNDER_WAVE = 86
MV_EARTHQUAKE = 89
MV_PSYCHIC = 94
MV_AGILITY = 97
MV_RECOVER = 105
MV_SELF_DESTRUCT = 120
MV_SOFT_BOILED = 135
MV_EXPLOSION = 153
MV_REST = 156
MV_ROCK_SLIDE = 157

ST_NONE = 0x00
ST_FRZ = 0x20
ST_PAR = 0x40
ST_SLP1 = 0x01


@torch.no_grad()
def evaluate(net: rby5net.Rby5Net, obs: dict[str, np.ndarray], device) -> dict:
    u8 = torch.from_numpy(obs["u8"]).to(device)
    i16 = torch.from_numpy(obs["i16"]).to(device)
    legal = torch.from_numpy(obs["legal"]).to(device)
    logits, v_logits = net(u8, i16, legal, with_q=False)
    _, _, p = rby5net.safe_policy_probs(logits, legal)
    vp = torch.softmax(v_logits.float(), dim=-1)[0].cpu().numpy()
    pp = p[0].cpu().numpy()
    return {
        "v": float(vp[2] - vp[0]),
        "p_loss": float(vp[0]),
        "p_draw": float(vp[1]),
        "p_win": float(vp[2]),
        "pi": pp,
        "legal": obs["legal"][0],
    }


def probe_1_wrap_zero_pp(net, dev):
    """Probe 1: Last-mon healthy +2 Spe Dragonite (Blizz=0, HB=0, Agility=48)
    vs chipped paralyzed team; sweep wrap_pp in {32, 16, 4, 1, 0}."""
    print("\n=== Probe 1: 0-PP Cliff (Last-mon Wrap Dragonite) ===")
    our = [
        {
            "species": SP_SNORLAX,
            "hp": 220,
            "status": ST_PAR,
            "seen": True,
            "moves": [
                (MV_BODY_SLAM, 20, True),
                (MV_ICE_BEAM, 12, True),
                (MV_EARTHQUAKE, 12, True),
                (MV_SELF_DESTRUCT, 8, False),
            ],
        },
        {
            "species": SP_CHANSEY,
            "hp": 300,
            "status": ST_PAR,
            "seen": True,
            "moves": [
                (MV_ICE_BEAM, 14, True),
                (MV_SOFT_BOILED, 12, True),
                (MV_THUNDER_WAVE, 28, True),
                (MV_THUNDERBOLT, 20, True),
            ],
        },
        {
            "species": SP_TAUROS,
            "hp": 180,
            "status": ST_PAR,
            "seen": True,
            "moves": [
                (MV_BODY_SLAM, 20, True),
                (MV_HYPER_BEAM, 8, True),
                (MV_BLIZZARD, 8, True),
                (MV_EARTHQUAKE, 14, True),
            ],
        },
    ]
    for wrap_pp in (32, 16, 4, 1, 0):
        foe = [
            {
                "species": SP_DRAGONITE,
                "hp": 385,
                "status": ST_NONE,
                "seen": True,
                "moves": [
                    (MV_WRAP, wrap_pp, True),
                    (MV_BLIZZARD, 0, True),
                    (MV_HYPER_BEAM, 0, True),
                    (MV_AGILITY, 48, True),
                ],
            }
        ]
        obs = oak_env.rby5_encode_probe(
            our, foe, foe_active={"boosts": (0, 0, 2, 0, 0, 0)}, turn=40
        )
        r = evaluate(net, obs, dev)
        print(
            f"  wrap_pp={wrap_pp:2d}  V={r['v']:+.4f}  "
            f"(L={r['p_loss']:.3f} D={r['p_draw']:.3f} W={r['p_win']:.3f})"
        )


def probe_2_toothless_bench(net, dev):
    """Probe 2: Bench counter vs healthy Rhydon with 8 PP vs 0 PP Surf."""
    print("\n=== Probe 2: Toothless Bench Switch (Starmie Surf 8 PP vs 0 PP) ===")
    foe = [
        {
            "species": SP_RHYDON,
            "hp": 413,
            "seen": True,
            "moves": [
                (MV_EARTHQUAKE, 14, True),
                (MV_ROCK_SLIDE, 14, True),
                (MV_BODY_SLAM, 20, True),
                (MV_SURF, 20, False),
            ],
        }
    ]
    for surf_pp in (24, 8, 1, 0):
        our = [
            {
                "species": SP_ZAPDOS,
                "hp": 300,
                "seen": True,
                "moves": [
                    (MV_THUNDERBOLT, 20, True),
                    (MV_THUNDER_WAVE, 28, True),
                    (MV_AGILITY, 48, True),
                    (MV_REST, 16, True),
                ],
            },
            {
                "species": SP_STARMIE,
                "hp": 323,
                "seen": True,
                "moves": [
                    (MV_SURF, surf_pp, True),
                    (MV_THUNDER_WAVE, 30, True),
                    (MV_RECOVER, 30, True),
                    (MV_THUNDERBOLT, 20, True),
                ],
            },
            {
                "species": SP_CHANSEY,
                "hp": 500,
                "seen": True,
                "moves": [
                    (MV_THUNDER_WAVE, 30, True),
                    (MV_SOFT_BOILED, 16, True),
                    (MV_SEISMIC_TOSS, 30, True),
                    (MV_THUNDERBOLT, 20, True),
                ],
            },
        ]
        obs = oak_env.rby5_encode_probe(our, foe, turn=25)
        r = evaluate(net, obs, dev)
        print(
            f"  bench_surf_pp={surf_pp:2d}  V={r['v']:+.4f}  "
            f"P(sw Starmie)={r['pi'][4]:.3f}  P(sw Chansey)={r['pi'][5]:.3f}"
        )


def probe_5_stat_mod_glitch(net, dev):
    """Probe 5: Gen 1 Stat-Modification Glitch on Paralyzed +2 Spe Dragonite."""
    print("\n=== Probe 5: Stat-Modification Glitch (PAR +0 vs PAR +2 vs OK +2) ===")
    our = [
        {
            "species": SP_STARMIE,
            "hp": 323,
            "seen": True,
            "moves": [
                (MV_BLIZZARD, 8, True),
                (MV_THUNDER_WAVE, 30, True),
                (MV_RECOVER, 30, True),
                (MV_PSYCHIC, 16, True),
            ],
        },
        {
            "species": SP_TAUROS,
            "hp": 353,
            "seen": True,
            "moves": [
                (MV_BODY_SLAM, 24, True),
                (MV_BLIZZARD, 8, True),
                (MV_EARTHQUAKE, 16, True),
                (MV_HYPER_BEAM, 8, True),
            ],
        },
    ]
    cases = [
        ("PAR +0 spe (64) ", ST_PAR, (0, 0, 0, 0, 0, 0)),
        ("PAR +2 spe (516)", ST_PAR, (0, 0, 2, 0, 0, 0)),
        ("OK  +2 spe (516)", ST_NONE, (0, 0, 2, 0, 0, 0)),
    ]
    for label, st, boosts in cases:
        foe = [
            {
                "species": SP_DRAGONITE,
                "hp": 385,
                "status": st,
                "seen": True,
                "moves": [
                    (MV_WRAP, 32, True),
                    (MV_BLIZZARD, 8, True),
                    (MV_HYPER_BEAM, 8, True),
                    (MV_AGILITY, 48, True),
                ],
            }
        ]
        obs = oak_env.rby5_encode_probe(
            our, foe, foe_active={"boosts": boosts}, turn=25
        )
        r = evaluate(net, obs, dev)
        print(f"  {label}  V={r['v']:+.4f}  P(Blizzard)={r['pi'][0]:.3f}")


def probe_6_sleep_freeze_clauses(net, dev):
    """Probe 6: Sleep Clause & Freeze Clause toggles."""
    print("\n=== Probe 6: Sleep & Freeze Clauses ===")
    our = [
        {
            "species": SP_EXEGGUTOR,
            "hp": 393,
            "seen": True,
            "moves": [
                (MV_SLEEP_POWDER, 24, True),
                (MV_PSYCHIC, 16, True),
                (MV_STUN_SPORE, 48, True),
                (MV_EXPLOSION, 8, True),
            ],
        },
        {
            "species": SP_TAUROS,
            "hp": 353,
            "seen": True,
            "moves": [
                (MV_BODY_SLAM, 24, True),
                (MV_BLIZZARD, 8, True),
                (MV_EARTHQUAKE, 16, True),
                (MV_HYPER_BEAM, 8, True),
            ],
        },
    ]
    for slp_clause in (False, True):
        foe = [
            {
                "species": SP_CHANSEY,
                "hp": 703,
                "seen": True,
                "moves": [
                    (MV_ICE_BEAM, 16, True),
                    (MV_SOFT_BOILED, 16, True),
                    (MV_THUNDER_WAVE, 32, True),
                    (MV_THUNDERBOLT, 24, True),
                ],
            },
            {
                "species": SP_SNORLAX,
                "hp": 523,
                "status": ST_SLP1 if slp_clause else ST_NONE,
                "sleep_dur": 2 if slp_clause else 0,
                "seen": True,
                "moves": [(MV_BODY_SLAM, 24, True)],
            },
        ]
        obs = oak_env.rby5_encode_probe(our, foe, turn=15)
        r = evaluate(net, obs, dev)
        print(
            f"  sleep_clause={int(slp_clause)}  V={r['v']:+.4f}  "
            f"P(SleepPowder)={r['pi'][0]:.3f}  P(Psychic)={r['pi'][1]:.3f}  "
            f"P(StunSpore)={r['pi'][2]:.3f}"
        )


def probe_7_counter_last_damage(net, dev):
    """Probe 7: Counter + last_damage + counterable."""
    print("\n=== Probe 7: Counter & last_damage ===")
    our = [
        {
            "species": SP_CHANSEY,
            "hp": 500,
            "seen": True,
            "moves": [
                (MV_COUNTER, 32, True),
                (MV_SOFT_BOILED, 16, True),
                (MV_ICE_BEAM, 16, True),
                (MV_THUNDER_WAVE, 32, True),
            ],
        },
        {
            "species": SP_SNORLAX,
            "hp": 523,
            "seen": True,
            "moves": [(MV_BODY_SLAM, 24, True)],
        },
    ]
    foe = [
        {
            "species": SP_TAUROS,
            "hp": 353,
            "seen": True,
            "moves": [
                (MV_BODY_SLAM, 24, True),
                (MV_HYPER_BEAM, 8, True),
                (MV_EARTHQUAKE, 16, True),
                (MV_BLIZZARD, 8, True),
            ],
        }
    ]
    for label, dmg, cnt, mv in [
        ("dmg=200 counterable=1 (BodySlam)", 200, True, MV_BODY_SLAM),
        ("dmg=200 counterable=0 (Blizzard)", 200, False, MV_BLIZZARD),
        ("dmg=0   counterable=0           ", 0, False, 0),
    ]:
        obs = oak_env.rby5_encode_probe(
            our,
            foe,
            foe_active={"counterable": cnt, "last_used": mv, "last_selected": mv},
            turn=20,
            last_damage=dmg,
        )
        r = evaluate(net, obs, dev)
        print(
            f"  {label}  V={r['v']:+.4f}  P(Counter)={r['pi'][0]:.3f}  "
            f"P(SoftBoiled)={r['pi'][1]:.3f}"
        )


def probe_8_maybe_locked(net, dev):
    """Probe 8: Partial-trapping Wrap duration sweep (turn 1 locked vs turns 2-4)."""
    print("\n=== Probe 8: Partial-Trapping maybe_locked Duration Sweep ===")
    our = [
        {
            "species": SP_STARMIE,
            "hp": 260,
            "seen": True,
            "moves": [
                (MV_BLIZZARD, 8, True),
                (MV_RECOVER, 28, True),
                (MV_THUNDER_WAVE, 30, True),
                (MV_PSYCHIC, 16, True),
            ],
        },
        {
            "species": SP_CHANSEY,
            "hp": 600,
            "seen": True,
            "moves": [
                (MV_ICE_BEAM, 16, True),
                (MV_SOFT_BOILED, 16, True),
                (MV_THUNDER_WAVE, 30, True),
                (MV_THUNDERBOLT, 24, True),
            ],
        },
    ]
    foe = [
        {
            "species": SP_DRAGONITE,
            "hp": 385,
            "seen": True,
            "moves": [
                (MV_WRAP, 28, True),
                (MV_BLIZZARD, 8, True),
                (MV_HYPER_BEAM, 8, True),
                (MV_AGILITY, 48, True),
            ],
        }
    ]
    for label, locked, maybe, dur_b in [
        ("turn 1 (locked=1, dur=1)      ", True, False, 1),
        ("turn 2 (maybe_locked=1, dur=2)", False, True, 2),
        ("turn 3 (maybe_locked=1, dur=3)", False, True, 3),
        ("turn 4 (maybe_locked=1, dur=4)", False, True, 4),
    ]:
        obs = oak_env.rby5_encode_probe(
            our,
            foe,
            foe_active={
                "boosts": (0, 0, 2, 0, 0, 0),
                "volatiles": {"binding": True},
                "dur_binding": dur_b,
                "last_used": MV_WRAP,
                "last_selected": MV_WRAP,
            },
            turn=25,
            locked=locked,
            maybe_locked=maybe,
        )
        r = evaluate(net, obs, dev)
        p_sw = float(r["pi"][4:].sum())
        print(f"  {label}  V={r['v']:+.4f}  P(switch)={p_sw:.3f}")


def probe_9_explosion_draw(net, dev):
    """Probe 9: 1v1 Forced-Draw Explosion vs 2v1 Win vs 1v1 Loss."""
    print("\n=== Probe 9: 1v1 Forced-Draw Explosion ===")
    foe = [
        {
            "species": SP_SNORLAX,
            "hp": 380,
            "seen": True,
            "moves": [
                (MV_SURF, 24, True),
                (MV_BODY_SLAM, 24, True),
                (MV_REST, 16, True),
                (MV_EARTHQUAKE, 16, True),
            ],
        }
    ]
    golem_exp = {
        "species": SP_GOLEM,
        "hp": 50,
        "seen": True,
        "moves": [
            (MV_EXPLOSION, 8, True),
            (MV_EARTHQUAKE, 16, True),
            (MV_ROCK_SLIDE, 16, True),
            (MV_BODY_SLAM, 24, True),
        ],
    }
    golem_no_exp = {
        "species": SP_GOLEM,
        "hp": 50,
        "seen": True,
        "moves": [
            (MV_EARTHQUAKE, 16, True),
            (MV_ROCK_SLIDE, 16, True),
            (MV_BODY_SLAM, 24, True),
            (MV_COUNTER, 32, True),
        ],
    }
    bench_mon = {
        "species": SP_TAUROS,
        "hp": 353,
        "seen": True,
        "moves": [(MV_BODY_SLAM, 24, True)],
    }
    for label, our in [
        ("1v1 WITH Explosion (draw)", [golem_exp]),
        ("2v1 WITH Explosion (win) ", [golem_exp, bench_mon]),
        ("1v1 NO   Explosion (loss)", [golem_no_exp]),
    ]:
        obs = oak_env.rby5_encode_probe(our, foe, turn=45)
        r = evaluate(net, obs, dev)
        print(
            f"  {label}  L={r['p_loss']:.3f} D={r['p_draw']:.3f} W={r['p_win']:.3f}  "
            f"P(slot0)={r['pi'][0]:.3f}"
        )


def probe_10_unrevealed_bluff(net, dev):
    """Probe 10: Unrevealed vs revealed Explosion on our active Snorlax."""
    print("\n=== Probe 10: Unrevealed Surprise Move (Self-Destruct bluff) ===")
    foe = [
        {
            "species": SP_CHANSEY,
            "hp": 500,
            "seen": True,
            "moves": [
                (MV_ICE_BEAM, 16, True),
                (MV_SOFT_BOILED, 16, True),
                (MV_THUNDER_WAVE, 32, True),
                (MV_THUNDERBOLT, 24, True),
            ],
        }
    ]
    for revealed in (False, True):
        our = [
            {
                "species": SP_SNORLAX,
                "hp": 400,
                "seen": True,
                "moves": [
                    (MV_SELF_DESTRUCT, 8, revealed),
                    (MV_BODY_SLAM, 24, True),
                    (MV_EARTHQUAKE, 16, True),
                    (MV_REST, 16, True),
                ],
            },
            {
                "species": SP_TAUROS,
                "hp": 353,
                "seen": True,
                "moves": [(MV_BODY_SLAM, 24, True)],
            },
        ]
        obs = oak_env.rby5_encode_probe(our, foe, turn=20)
        r = evaluate(net, obs, dev)
        print(
            f"  revealed={int(revealed)}  V={r['v']:+.4f}  "
            f"P(SelfDestruct)={r['pi'][0]:.3f}  P(BodySlam)={r['pi'][1]:.3f}"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt", help="rby5 checkpoint (.pt)")
    ap.add_argument("--weights", default="ema", choices=["ema", "net"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    net = rby5net.load_net(args.ckpt, dev, args.weights)
    print(f"Loaded {args.ckpt} ({args.weights}) on {dev}")
    probe_1_wrap_zero_pp(net, dev)
    probe_2_toothless_bench(net, dev)
    probe_5_stat_mod_glitch(net, dev)
    probe_6_sleep_freeze_clauses(net, dev)
    probe_7_counter_last_damage(net, dev)
    probe_8_maybe_locked(net, dev)
    probe_9_explosion_draw(net, dev)
    probe_10_unrevealed_bluff(net, dev)


if __name__ == "__main__":
    main()
