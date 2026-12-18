#!/usr/bin/env python3
"""Contrastive-LM CLM intent policy + MDN continuous controls on rule-vs-rule MESSI traces.

The state of one player at one decision frame is written as text (own attack frame), with the
team's tactical plan in the prompt, and encoded by frozen Qwen3-8B (last-token pooling, vLLM
pooling server). On top of the embedding:

  intent  the CLM heads (warm-started from CLM_v0.1-8B): score = exp(s) cos(state_head(e), action_head(a))
          against the six MESSI intent texts, masked to -inf where MESSI's intent_availability_hint
          forbids the intent (a player who cannot reach the ball keeps only MOVE)
  params  an MDN on non-MOVE rows only: K diagonal Gaussians over the rule's 7 continuous controls
          (move 2, force_to_ball 2, launch 1, spin 2), one mixture per intent. Its input is a projection of
          the embedding (--mdn_input trunk) or the CLM state head output (head), plus detached CLM softmax,
          the hint, optionally the cosines (--aux softmax_cos) and exact simulator numbers + time / history
          (features(); --no_numeric drops them). The state text rounds positions to metres and has no history.
  options --clm_numeric adds the same numbers to the CLM state side; --rule_traces adds the rule's memory as
          auxiliary targets; --augment adds jittered copies of PASS / SHOT / CHALLENGE rows. Event metrics use +-1 s.
          MOVE rows go to the separate movement model (move_model.py).

Traces come from `rule_tactics simulate --full` (decision frames, the rule's IntentAction and the hint).

  embed   traces -> texts -> embeddings shards (+ labels); prints encoding time per state
  bench   encoding latency of one state (cold / prefix-cached) and batched throughput
  train   intent heads + MDN; test metrics
  tactic  same test states with every tactic in the prompt: does the chosen action change?

Runs in the Base/CLM venv (torch, requests); the encoder server:
  GPU=1 UTIL=0.45 Base/CLM/serve_qwen3_8b.sh
"""

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Base" / "CLM" / "src"))

TACTICS = ("salida_lavolpiana", "juego_de_posicion", "gegenpress", "catenaccio", "zona_mista")
# Plan docstrings of footballworld.policies.rule_based.tactical_plan.TacticalPlan.
TACTIC_TEXT = {
    "salida_lavolpiana": "Salida Lavolpiana. A central midfielder drops between the centre backs as the full backs advance.",
    "juego_de_posicion": "Juego de Posicion. Wide and half-space occupation preserves three staggered pass lines.",
    "gegenpress": "Gegenpress. A compact local squeeze follows a recent possession loss.",
    "catenaccio": "Catenaccio. A deeper compact block protects the centre before vertical transition.",
    "zona_mista": "Zona Mista. A zonal block adds wide-role marking and wide progression.",
}
INTENTS = ("MOVE", "CONTROL", "PASS", "SHOT", "CLEAR", "CHALLENGE")
INTENT_TEXT = (
    "MOVE: run or reposition without touching the ball",
    "CONTROL: receive, trap or dribble the ball",
    "PASS: kick the ball to a teammate",
    "SHOT: shoot at the opponent goal",
    "CLEAR: kick the ball away from danger",
    "CHALLENGE: tackle the opponent who has the ball",
)
INSTRUCTIONS = "Which action should this player take now?"
RESTARTS = {0: "Open play", 1: "Kick-off", 2: "Throw-in", 3: "Goal kick", 4: "Corner kick", 5: "Free kick",
            6: "Penalty kick", 7: "Goalkeeper holds the ball"}
CONTROLS = ("move_x", "move_y", "force_x", "force_y", "launch", "spin_side", "spin_back")
from .spec_obs import SPEC_DIM, load_trace, own_role, spec_block, ROLE_NAMES
GEOM_DIM = 120  # self 4, ball 6, 22 players x 5 (own team first), derived from the spec observation
NUM_DIM = GEOM_DIM + SPEC_DIM  # + Markov_observe.yaml actor block (no roster-slot identity)
from .spec_obs import SPEC_SELF_GK
IS_GK = GEOM_DIM + SPEC_SELF_GK   # is_goalkeeper of the player (spec own entity) inside numeric_features


# ---------------------------------------------------------------- text

def _xy(v, d):
    return f"({v[0] * d + 0:.0f},{v[1] * d + 0:.0f})".replace("-0,", "0,").replace("-0)", "0)")


def _v(v, d):
    return f"({v[0] * d:.1f},{v[1] * d:.1f})"


def team_prefix(t, f, team, plan):
    """Shared prompt part of one team at one frame (prefix-cached by vLLM): tactic, clock, score, ball, players."""
    d = float(t["direction"][f, team])
    sec = int(t["tick"][f]) // 10
    half = "second half" if t["half_end"][f] >= 0 else "first half"
    us, them = (0, 1) if team == 0 else (1, 0)
    score = t["score"][f]
    pos, vel, on = t["players"][f], t["player_velocity"][f], t["on_pitch"][f]
    ball, bv = t["ball"][f], t["ball_velocity"][f]
    p, pt = int(t["possessor"][f]), int(t["possession_team"][f])
    if p >= 0:
        owner = f"{'us' if p // 11 == team else 'them'} #{p % 11 + 1}"
    elif pt >= 0:
        owner = f"loose, last {'ours' if pt == team else 'theirs'}"
    else:
        owner = "loose"
    restart = RESTARTS.get(int(t["restart"][f]), "Restart")
    if int(t["restart"][f]) > 0 and t["restart_team"][f] >= 0:
        restart += f" for {'us' if t['restart_team'][f] == team else 'them'}"
    side = lambda k: "; ".join(f"#{j % 11 + 1} {_xy(pos[j], d)} v{_v(vel[j], d)}"
                               for j in range(11 * k, 11 * k + 11) if on[j])
    return (f"Football match, 11 vs 11, pitch 105 x 68 m. We attack toward x=+52.5.\n"
            f"Our tactic: {TACTIC_TEXT[plan]}\n"
            f"Time {sec // 60}:{sec % 60:02d}, {half}. Score: us {score[us]}, them {score[them]}. {restart}.\n"
            f"Ball {_xy(ball, d)} height {ball[2]:.1f} m, velocity {_v(bv, d)} m/s. Possession: {owner}.\n"
            f"Us: {side(team)}\nThem: {side(1 - team)}\n")


def player_suffix(t, f, j):
    team = j // 11
    d = float(t["direction"][f, team])
    dist = float(np.linalg.norm(t["ball"][f, :2] - t["players"][f, j]))
    reach = "yes" if t["hint"][f, j, 1:].any() else "no"
    return (f"Player: our #{j % 11 + 1} at {_xy(t['players'][f, j], d)}, {dist:.1f} m from the ball. "
            f"Can play the ball: {reach}.\n\n{INSTRUCTIONS}")


def numeric_features(t, f, j):
    """[n, NUM_DIM] exact state of player j at frame f in the team's attack frame (own team first, roster order)."""
    f, j = np.asarray(f), np.asarray(j)
    n, team = len(f), j // 11
    d = t["direction"][f, team].astype(np.float32)[:, None]
    pos, vel = t["players"][f] * d[..., None], t["player_velocity"][f] * d[..., None]
    row = np.arange(n)
    me, my_v = pos[row, j], vel[row, j]
    ball, bv = t["ball"][f], t["ball_velocity"][f]
    order = (np.arange(22)[None] + 11 * team[:, None]) % 22
    on = t["on_pitch"][f][row[:, None], order].astype(np.float32)[..., None]
    rel = (pos[row[:, None], order] - me[:, None]) * on / 52.5
    rv = vel[row[:, None], order] * on / 10.0
    return np.concatenate([me / 52.5, my_v / 10.0, (ball[:, :2] * d - me) / 52.5, ball[:, 2:3] / 10.0,
                           bv[:, :2] * d / 30.0, bv[:, 2:3] / 30.0, np.concatenate([rel, rv, on], -1).reshape(n, -1),
                           spec_block(t, f, j)], -1).astype(np.float32)


# ---------------------------------------------------------------- prompt v2: exact numbers, history, shot geometry

GOAL_HALF_WIDTH = 3.66


def _p(x):
    return f"{x:.1f}".replace("-0.0", "0.0")


def _xy2(v, d):
    return f"({_p(v[0] * d)},{_p(v[1] * d)})"


def text_history(t):
    """Per-trace arrays the v2 prompt reads (all causal: past own decisions and observed possession / contacts)."""
    it = t["intent"]
    pt, ps = t["possession_team"], t["possessor"]
    return {"since_kick": _before(_since(it >= 2, 100), 100), "since_ctrl": _before(_since(it == 1, 100), 100),
            "since_touch": _since(t["contact_actor"][:, None] == np.arange(22)[None], 100),
            "team_age": _since(np.r_[True, pt[1:] != pt[:-1]], 300), "carrier_age": _since(np.r_[True, ps[1:] != ps[:-1]], 300),
            "prev": np.concatenate([np.full_like(it[:1], -1), it[:-1]])}


def score_text(index):
    """Score-difference bucket (spec: clip(own - opponent, -3, 3)); the exact score is not public to the actor."""
    diff = index - 3
    if diff == 0:
        return "level"
    word = "we lead" if diff > 0 else "we trail"
    return f"{word} by {abs(diff)}{' or more' if abs(diff) == 3 else ''}"


def team_prefix_v2(t, f, team, plan, plan_them=None):
    """plan_them is ignored: the opponent tactic is not part of the actor observation (Markov_observe.yaml)."""
    d = float(t["direction"][f, team])
    sec = int(t["tick"][f]) // 10
    half = "second half" if t["half_end"][f] >= 0 else "first half"
    pos, vel, on = t["players"][f], t["player_velocity"][f], t["on_pitch"][f]
    ball, bv = t["ball"][f], t["ball_velocity"][f]
    p, pt = int(t["possessor"][f]), int(t["possession_team"][f])
    role =lambda j: ROLE_NAMES[int(own_role(t, np.array([f]), np.array([j]))[0])]
    owner = (f"us, our {role(p)}" if p >= 0 and p // 11 == team else "them" if p >= 0 else
             f"loose, last {'ours' if pt == team else 'theirs'}" if pt >= 0 else "loose")
    restart = RESTARTS.get(int(t["restart"][f]), "Restart")
    if int(t["restart"][f]) > 0 and t["restart_team"][f] >= 0:
        restart += f" for {'us' if t['restart_team'][f] == team else 'them'}"
    side = lambda k: "; ".join(f"{role(j) + ' ' if k == team else ''}{_xy2(pos[j], d)} v{_xy2(vel[j], d)}"
                               for j in range(11 * k, 11 * k + 11) if on[j])
    return (f"Football match, 11 vs 11, pitch 105 x 68 m. We attack toward x=+52.5, goal mouth y in [-3.66, 3.66].\n"
            f"Our tactic: {TACTIC_TEXT[plan]}\n"
            f"Time {sec // 60}:{sec % 60:02d}, {half}. Score: {score_text(int(t['score_index'][f, team]))}. {restart}.\n"
            f"Ball {_xy2(ball, d)} height {_p(ball[2])} m, velocity {_xy2(bv, d)} m/s, vertical {_p(bv[2])} m/s. "
            f"Possession: {owner}.\nUs: {side(team)}\nThem: {side(1 - team)}\n")


def player_suffix_v2(t, f, j, h):
    team = j // 11
    d = float(t["direction"][f, team])
    me = t["players"][f, j] * d
    dist = float(np.linalg.norm(t["ball"][f, :2] - t["players"][f, j]))
    gx, gy = 52.5 - me[0], -me[1]
    goal = float(np.hypot(gx, gy))
    a0, a1 = np.arctan2(-GOAL_HALF_WIDTH - me[1], gx), np.arctan2(GOAL_HALF_WIDTH - me[1], gx)
    opp = [k for k in range(11 * (1 - team), 11 * (1 - team) + 11) if t["on_pitch"][f, k]]
    blockers = 0
    for k in opp:
        q = t["players"][f, k] * d - me
        if 0 < q[0] < gx + 0.5 and a0 <= np.arctan2(q[1], q[0]) <= a1:
            blockers += 1
    keeper = min((float(np.linalg.norm(t["players"][f, k] * d - np.array([52.5, 0.0]))) for k in opp), default=0.0)
    near = min((float(np.linalg.norm((t["players"][f, k] - t["players"][f, j]))) for k in opp), default=0.0)
    allowed = ", ".join(INTENTS[c] for c in range(6) if t["hint"][f, j, c])
    prev = int(h["prev"][f, j])
    def ago(x):
        return "over 10 s ago" if x >= 100 else f"{x / 10:.1f} s ago"
    on_ball = "yes" if int(t["possessor"][f]) == j else "no"
    team_poss = int(t["possession_team"][f])
    poss = ("our team for " if team_poss == team else "their team for " if team_poss >= 0 else "nobody for ") + \
        f"{h['team_age'][f] / 10:.1f} s"
    return (f"Player: our {ROLE_NAMES[int(own_role(t, np.array([f]), np.array([j]))[0])]} at {_xy2(t['players'][f, j], d)}, velocity {_xy2(t['player_velocity'][f, j], d)}, "
            f"{_p(dist)} m from the ball. Has the ball: {on_ball} (current holder for {h['carrier_age'][f] / 10:.1f} s); "
            f"possession: {poss}.\n"
            f"Own last action: {INTENTS[prev] if prev >= 0 else 'none'}; last kick {ago(int(h['since_kick'][f, j]))}, "
            f"last control {ago(int(h['since_ctrl'][f, j]))}, last touch {ago(int(h['since_touch'][f, j]))}.\n"
            f"Goal {_p(goal)} m away, open angle {np.degrees(a1 - a0):.0f} deg, {blockers} opponents in the shot cone, "
            f"keeper {_p(keeper)} m from goal centre. Nearest opponent {_p(near)} m.\n"
            f"Allowed actions: {allowed}.\n\n{INSTRUCTIONS}")


# ---------------------------------------------------------------- encoder

class Encoder:
    def __init__(self, url, model="qwen3-8b", batch=64, threads=8):
        import requests
        self.url, self.model, self.batch, self.threads = url, model, batch, threads
        self.local = threading.local()
        self.requests = requests

    def _session(self):
        if not hasattr(self.local, "s"):
            self.local.s = self.requests.Session()
        return self.local.s

    def _fetch(self, texts, tries=5):
        import base64
        for k in range(tries):
            try:
                r = self._session().post(self.url, json={"model": self.model, "input": texts, "encoding_format": "base64",
                                                         "truncate_prompt_tokens": 2048}, timeout=600)
                r.raise_for_status()
                break
            except (self.requests.exceptions.Timeout, self.requests.exceptions.ConnectionError):
                if k == tries - 1:
                    raise
                time.sleep(30 * (k + 1))
        j = r.json()
        out = np.zeros((len(texts), 4096), np.float32)
        for e in j["data"]:
            out[e["index"]] = np.frombuffer(base64.b64decode(e["embedding"]), np.float32)
        return out, int(j["usage"]["prompt_tokens"])

    def __call__(self, texts):
        """-> ([n, 4096] float16 L2-normalised, prompt tokens)."""
        chunks = [texts[i:i + self.batch] for i in range(0, len(texts), self.batch)]
        with ThreadPoolExecutor(self.threads) as ex:
            got = list(ex.map(self._fetch, chunks))
        e = np.concatenate([g[0] for g in got])
        e /= np.linalg.norm(e, axis=-1, keepdims=True) + 1e-12
        return e.astype(np.float16), sum(g[1] for g in got)


# ---------------------------------------------------------------- embed

def select(t, ball_every, focus=0, focus_intents=(3, 4)):
    """(frame, player) rows for the CLM: players with any non-MOVE hint, every ball_every-th frame, kicks / challenges always.
    MOVE-only players never reach the CLM; they go straight to the movement model.
    focus > 0: only frames within +-focus frames of a focus_intents decision by anyone (extra matches for rare intents)."""
    ball = t["hint"][..., 1:].any(-1) & t["on_pitch"]
    keep = ball & ((np.arange(len(ball)) % ball_every == 0)[:, None] | (t["intent"] >= 2))
    if focus:
        hit = np.isin(t["intent"], focus_intents).any(1)
        near = np.convolve(hit.astype(np.int32), np.ones(2 * focus + 1, np.int32), "same") > 0
        keep &= near[:, None]
    return [(int(f), int(j)) for f, j in zip(*np.nonzero(keep))]


def labels_of(t, rows, plans):
    f, j = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    team = j // 11
    return {"frame": f, "player": j, "team": team, "plan": np.array([TACTICS.index(plans[k]) for k in team]),
            "intent": t["intent"][f, j], "action": t["action"][f, j], "hint": t["hint"][f, j],
            "live": t["live"][f]}


def embed(a):
    enc = Encoder(a.url, batch=a.batch, threads=a.threads)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(Path(a.traces).glob("*.npz"))
    log = open(out / "embed_time.jsonl", "a")
    for path in paths:
        dst = out / f"{path.stem}.npz"
        if dst.exists():
            continue
        with np.load(path) as z:
            t = {k: z[k] for k in z.files}
        plans = [str(p) for p in t["plans"]]
        rows = select(t, a.ball_every, a.focus)
        if a.prompt == "v2":
            h = text_history(t)
            texts = [team_prefix_v2(t, f, j // 11, plans[j // 11], plans[1 - j // 11]) + player_suffix_v2(t, f, j, h)
                     for f, j in rows]
        else:
            texts = [team_prefix(t, f, j // 11, plans[j // 11]) + player_suffix(t, f, j) for f, j in rows]
        start = time.time()
        e, tokens = enc(texts)
        sec = time.time() - start
        np.savez(dst, emb=e, **labels_of(t, rows, plans))
        rec = {"match": path.stem, "states": len(texts), "tokens": tokens, "seconds": round(sec, 1),
               "ms_per_state": round(1000 * sec / len(texts), 2), "tokens_per_state": round(tokens / len(texts), 1)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec), flush=True)


def bench(a):
    """Encoding time of one state: alone and cold, alone with its team prefix cached, and in a big batch."""
    enc = Encoder(a.url, batch=a.batch, threads=a.threads)
    path = sorted(Path(a.traces).glob("*.npz"))[0]
    with np.load(path) as z:
        t = {k: z[k] for k in z.files}
    plans = [str(p) for p in t["plans"]]
    rng = np.random.default_rng(0)
    frames = rng.choice(len(t["tick"]), min(40, len(t["tick"])), replace=False)
    one = Encoder(a.url, batch=1, threads=1)
    cold, warm = [], []
    for f in frames:
        pre = team_prefix(t, f, 0, plans[0])
        s = time.time(); one([pre + player_suffix(t, f, 3)]); cold.append(time.time() - s)
        s = time.time(); one([pre + player_suffix(t, f, 7)]); warm.append(time.time() - s)
    texts = [team_prefix(t, f, j // 11, plans[j // 11]) + player_suffix(t, f, j)
             for f in rng.choice(len(t["tick"]), min(200, len(t["tick"])), replace=False) for j in range(22)]
    s = time.time(); _, tokens = enc(texts); sec = time.time() - s
    res = {"single_cold_ms": round(1000 * float(np.median(cold)), 1),
           "single_prefix_cached_ms": round(1000 * float(np.median(warm)), 1),
           "batch_states": len(texts), "batch_ms_per_state": round(1000 * sec / len(texts), 2),
           "batch_states_per_s": round(len(texts) / sec, 1), "tokens_per_state": round(tokens / len(texts), 1),
           "full_frame_22_players_ms": round(22 * 1000 * sec / len(texts), 1)}
    print(json.dumps(res, indent=2))
    if a.output:
        Path(a.output).mkdir(parents=True, exist_ok=True)
        (Path(a.output) / "bench.json").write_text(json.dumps(res, indent=2))


# ---------------------------------------------------------------- features

HIST_DIM = 28
FEAT_DIM = NUM_DIM + HIST_DIM
TRACE_KEYS = ("direction", "players", "player_velocity", "ball", "ball_velocity", "on_pitch", "intent", "possessor",
              "possession_team", "control_ticks", "contact_actor", "restart", "live", "tick", "half_end", "score")
TOLERANCE = 10  # event metrics: +-1 s at the 10 Hz control rate


def _since(mask, cap):
    """Frames since mask was last True at or before each frame (time axis 0), capped."""
    T = len(mask)
    now = np.arange(T).reshape((T,) + (1,) * (mask.ndim - 1))
    last = np.maximum.accumulate(np.where(mask, now, -10 ** 9), axis=0)
    return np.minimum(now - last, cap)


def _before(x, cap):
    """The value of a per-frame quantity one frame earlier (a decision only knows its own past choices)."""
    return np.concatenate([np.full_like(x[:1], cap), np.minimum(x[:-1] + 1, cap)])


def history_features(t, f, j):
    """[n, HIST_DIM] causal time / history information of player j at frame f: own previous three intents, time since
    the own last kick / control decision and touch, possession and carrier ages, restart age, clock and score.
    Everything is computable from the observation history and the player's own past actions."""
    f, j = np.asarray(f), np.asarray(j)
    team = j // 11
    it = t["intent"]
    prev = np.stack([np.where(f - k >= 0, it[np.maximum(f - k, 0), j], -1) for k in (1, 2, 3)], -1)
    onehot = (prev[..., None] == np.arange(6)).astype(np.float32).reshape(len(f), 18)
    kick = _before(_since(it >= 2, 100), 100)[f, j] / 100.0
    ctrl = _before(_since(it == 1, 100), 100)[f, j] / 100.0
    touch = _since(t["contact_actor"][:, None] == np.arange(22)[None], 100)[f, j] / 100.0
    pt, ps = t["possession_team"], t["possessor"]
    team_age = _since(np.r_[True, pt[1:] != pt[:-1]], 300)[f] / 300.0
    carrier_age = _since(np.r_[True, ps[1:] != ps[:-1]], 300)[f] / 300.0
    live_age = _since(~(t["live"] & (t["restart"] == 0)), 300)[f] / 300.0
    ctl = np.log1p(np.clip(t["control_ticks"][f], 0, 1000)) / np.log(1001.0)
    # clock, period and the score bucket are already in the spec block (numeric_features)
    cols = [kick, ctrl, touch, team_age, (pt[f] == team).astype(np.float32), (pt[f] < 0).astype(np.float32),
            carrier_age, (ps[f] == j).astype(np.float32), ctl, live_age]
    return np.concatenate([onehot, np.stack(cols, -1)], -1).astype(np.float32)


def features(t, f, j):
    return np.concatenate([numeric_features(t, f, j), history_features(t, f, j)], -1)


# Rule memory used as auxiliary targets (rule_tactics simulate --rule_state). Classification: (name, classes, fn).
def aux_targets(rs, f, j):
    team = j // 11
    pr = rs["rs_planned_receiver"][f, j]
    receiver = np.where((pr >= 0) & (pr < 22) & (pr // 11 == team), pr % 11, 11)
    lc = rs["rs_loose_chaser"][f, j]
    chaser = (lc == j) if lc.max() > 1 else (lc > 0)
    cls = np.stack([np.clip(rs["rs_attack_phase"][f, j] + 1, 0, 15), receiver, chaser.astype(np.int64),
                    rs["rs_service_opportunity"][f, j].astype(np.int64)], -1).astype(np.int64)
    ages = [rs[f"rs_{k}"][f, j] for k in ("possession_age", "carrier_age", "secure_control_age", "counterpress_age",
                                           "restart_age", "planned_eta_ticks")]
    reg = np.stack([np.log1p(np.clip(a, 0, 1200)) / np.log(1201.0) for a in ages], -1).astype(np.float32)
    return cls, reg


AUX_CLASSES = (16, 12, 2, 2)
AUX_REG = 6


# ---------------------------------------------------------------- model

def split_of(stem):
    """Match index 3 -> test, 2 -> validation, 0-1 and every added match (index >= 4) -> train."""
    i = int(stem.split("__")[2])
    return "test" if i == 3 else "validation" if i == 2 else "train"


def load_split(src, split, traces, rule_traces=None):
    """src: one or more comma-separated embedding directories."""
    parts = []
    paths = sorted(p for s in src.split(",") for p in Path(s).glob("*.npz"))
    for m, p in enumerate(paths):
        if split_of(p.stem) == split:
            with np.load(p) as z:
                d = {k: z[k] for k in z.files}
            t = load_trace(Path(traces) / p.name, ("intent",))
            d["num"] = features(t, d["frame"], d["player"])
            d["match"] = np.full(len(d["intent"]), m)
            if rule_traces:
                with np.load(Path(rule_traces) / p.name) as z:
                    rs = {k: z[k] for k in z.files if k.startswith("rs_") or k in ("players", "intent")}
                assert np.array_equal(rs["intent"], t["intent"]), \
                    f"{p.name}: rule-state trace is not the same match"
                d["aux_cls"], d["aux_reg"] = aux_targets(rs, d["frame"], d["player"])
            parts.append(d)
    return {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}


def control_dims(train):
    """[6, 7] which controls each intent actually uses (the rule leaves the others constant)."""
    dims = np.zeros((6, 7), bool)
    for c in range(6):
        y = train["action"][train["intent"] == c]
        if len(y) > 1:
            dims[c] = y.std(0) > 1e-3
    return dims


def build(cfg, init_ckpt):
    """-> dict: sh / ah (CLM heads), scale, num (exact numbers into the CLM state side, zero-initialised so training
    starts from the plain language CLM), aux (rule-memory heads), mdn."""
    import torch
    import torch.nn as nn
    from clm.heads import make_head

    ck = torch.load(init_ckpt, map_location="cpu") if init_ckpt else None
    hc = ck["cfg"] if ck else {"width": 1536, "depth": 3, "activation": "gelu", "layernorm": True}
    kw = dict(width=hc["width"], depth=hc["depth"], proj=512, activation=hc.get("activation", "gelu"),
              layernorm=hc.get("layernorm", False), residual=hc.get("residual", False))
    sh, ah = make_head(**kw), make_head(**kw)
    scale = nn.Parameter(torch.tensor(float(ck["logit_scale"]) if ck else 2.66))
    if ck:
        sh.load_state_dict(ck["state_head"]); ah.load_state_dict(ck["action_head"])
    K, D = cfg["K"], 7
    width = cfg["mdn_width"]
    aux_dim = 12 + (6 if cfg["aux"] == "softmax_cos" else 0) + (FEAT_DIM if cfg["numeric"] else 0)

    num = nn.Sequential(nn.Linear(FEAT_DIM, 1024), nn.GELU(), nn.LayerNorm(1024), nn.Linear(1024, 512))
    nn.init.zeros_(num[-1].weight); nn.init.zeros_(num[-1].bias)
    aux = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, sum(AUX_CLASSES) + AUX_REG))

    class MDN(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(4096 if cfg["mdn_input"] == "trunk" else 512, width), nn.GELU(),
                                       nn.LayerNorm(width))
            self.mix = nn.Sequential(nn.Linear(width + aux_dim, width), nn.GELU())
            self.out = nn.Linear(width, 6 * K * (1 + 2 * D))

        def forward(self, x, aux, intent):
            o = self.out(self.mix(torch.cat((self.trunk(x), aux), -1))).view(-1, 6, K, 1 + 2 * D)
            o = o[torch.arange(len(x)), intent]
            logit, mu, log_sigma = o[..., 0], torch.tanh(o[..., 1:1 + D]) * 1.05, o[..., 1 + D:].clamp(-5.0, 1.0)
            return logit, mu, log_sigma

    return {"sh": sh, "ah": ah, "scale": scale, "num": num, "aux": aux, "mdn": MDN()}


def mdn_nll(logit, mu, log_sigma, y, dims):
    """-log sum_k pi_k N(y | mu_k, sigma_k) over the intent's active controls ([n, 7] bool dims)."""
    import torch
    z = (y[:, None] - mu) / log_sigma.exp()
    lp = -0.5 * z ** 2 - log_sigma - 0.9189385
    lp = (lp * dims[:, None]).sum(-1)
    return -(torch.log_softmax(logit, -1) + lp).logsumexp(-1)


def state_rep(cfg, m, e, num):
    """CLM state vector before normalisation: the language state head, plus the exact numbers if --clm_numeric."""
    s = m["sh"](e)
    return s + m["num"](num) if cfg.get("clm_numeric") else s


def intent_scores(cfg, m, e, actions, hint, num):
    """Masked logits (-inf where the hint forbids the intent), unmasked cosines and the state vector."""
    import torch
    s = state_rep(cfg, m, e, num)
    zs = torch.nn.functional.normalize(s, dim=-1)
    za = torch.nn.functional.normalize(m["ah"](actions), dim=-1)
    cos = zs @ za.T
    return (m["scale"].exp().clamp(max=100.0) * cos).masked_fill(~hint, float("-inf")), cos, s


def mdn_inputs(cfg, m, e, lg, cos, hint, num):
    """(x, aux) of the MDN. Everything from the CLM is detached: the MDN loss never moves the intent heads."""
    import torch
    parts = [torch.softmax(lg, -1).detach(), hint.float()]
    if cfg["aux"] == "softmax_cos":
        parts.append((cos * hint).detach())
    if cfg["numeric"]:
        parts.append(num)
    return (e if cfg["mdn_input"] == "trunk" else m["sh"](e).detach()), torch.cat(parts, -1)


def aux_loss(m, s, cls, reg):
    import torch
    o = m["aux"](s)
    loss, k = 0.0, 0
    for i, c in enumerate(AUX_CLASSES):
        loss = loss + torch.nn.functional.cross_entropy(o[:, k:k + c], cls[:, i])
        k += c
    return loss / len(AUX_CLASSES) + torch.nn.functional.smooth_l1_loss(o[:, k:], reg, beta=0.05)


INTENT_KEYS = ("sh", "ah", "num", "aux")


def train(a):
    import copy

    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    data = {s: load_split(a.data, s, a.traces, a.rule_traces) for s in ("train", "validation", "test")}
    dims = control_dims(data["train"])
    cfg = {"K": a.K, "mdn_width": a.mdn_width, "dims": dims.tolist(), "init": a.init_ckpt, "intent_text": INTENT_TEXT,
           "mdn_input": a.mdn_input, "aux": a.aux, "numeric": not a.no_numeric, "clm_numeric": a.clm_numeric,
           "aux_targets": bool(a.rule_traces), "augment": a.augment, "aug_pos_m": a.aug_pos_m, "aug_emb": a.aug_emb, "aug_intents": a.aug_intents,
           "seed": a.seed}
    enc = Encoder(a.url)
    actions_np, _ = enc(list(INTENT_TEXT))
    actions = torch.tensor(actions_np, dtype=torch.float32, device=dev)
    m = build(cfg, a.init_ckpt)
    for k in ("sh", "ah", "num", "aux", "mdn"):
        m[k].to(dev)
    m["scale"] = torch.nn.Parameter(m["scale"].data.to(dev))
    heads = [*m["sh"].parameters(), *m["ah"].parameters(), m["scale"]]
    groups = [{"params": heads, "lr": a.lr_heads}, {"params": m["mdn"].parameters(), "lr": a.lr_mdn}]
    if a.clm_numeric:
        groups.append({"params": m["num"].parameters(), "lr": a.lr_mdn})
    if a.rule_traces:
        groups.append({"params": m["aux"].parameters(), "lr": a.lr_mdn})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    params = [p for g in groups for p in g["params"]]
    tr = data["train"]
    counts = np.bincount(tr["intent"][tr["hint"].sum(-1) > 1], minlength=6).astype(np.float64)
    cw = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** a.class_power, dtype=torch.float32, device=dev)
    cw = cw / cw.mean()
    dims_t = torch.tensor(dims, device=dev)
    T = {k: torch.as_tensor(v, device=dev) for k, v in tr.items() if k in ("intent", "hint", "action", "num", "player",
                                                                           "aux_cls", "aux_reg")}
    T["intent"] = T["intent"].long()
    E = {s: torch.as_tensor(d["emb"], device=dev) for s, d in data.items()}
    emb_std = float(E["train"][:20000].float().std())
    # Noise augmentation: extra copies of PASS / SHOT / CHALLENGE scenes with jittered positions and embedding.
    base = np.arange(len(tr["intent"]))
    rare = np.flatnonzero(np.isin(tr["intent"], [int(x) for x in a.aug_intents.split(",")]))
    slot_xy = torch.tensor(10 + 5 * np.arange(22)[:, None] + np.arange(2), device=dev)        # [22, 2]
    slot_on = torch.tensor(10 + 5 * np.arange(22) + 4, device=dev)
    self_slot = torch.as_tensor(tr["player"] % 11, device=dev)
    best_intent, best_mdn, history = float("inf"), float("inf"), []
    for epoch in range(a.epochs):
        for k in ("sh", "ah", "num", "aux", "mdn"):
            m[k].train()
        order = np.r_[base, np.tile(rare, a.augment)] if a.augment else base
        flag = np.r_[np.zeros(len(base), bool), np.ones(len(order) - len(base), bool)]
        p = rng.permutation(len(order))
        order, flag = torch.as_tensor(order[p], device=dev), torch.as_tensor(flag[p], device=dev)
        tot = {"intent": 0.0, "mdn": 0.0, "aux": 0.0}
        for s in range(0, len(order), a.train_batch):
            idx, aug = order[s:s + a.train_batch], flag[s:s + a.train_batch]
            e = E["train"][idx].float()
            it, hint, num = T["intent"][idx], T["hint"][idx], T["num"][idx].clone()
            if aug.any():
                n_aug = int(aug.sum())
                e[aug] = e[aug] + a.aug_emb * emb_std * torch.randn(n_aug, e.shape[1], device=dev)
                # The player and the ball move together (same ball-relative state, so the MESSI hint that allowed
                # this intent still holds); every other on-pitch player gets its own independent jitter.
                sub = num[aug]
                sub[:, :2] += a.aug_pos_m / 52.5 * torch.randn(n_aug, 2, device=dev)
                other = sub[:, slot_on] * (torch.arange(22, device=dev)[None] != self_slot[idx][aug][:, None])
                sub[:, slot_xy.ravel()] += (a.aug_pos_m / 52.5 * torch.randn(n_aug, 22, 2, device=dev)
                                            * other[..., None]).reshape(n_aug, 44)
                num[aug] = sub
            lg, cos, srep = intent_scores(cfg, m, e, actions, hint, num)
            multi = hint.sum(-1) > 1
            li = torch.nn.functional.cross_entropy(lg[multi], it[multi], weight=cw, reduction="sum") / max(int(multi.sum()), 1) \
                if multi.any() else lg.sum() * 0
            ball = it > 0
            x, mix = mdn_inputs(cfg, m, e, lg, cos, hint, num)
            lm = mdn_nll(*m["mdn"](x[ball], mix[ball], it[ball]), T["action"][idx][ball], dims_t[it[ball]]).mean() \
                if ball.any() else lg.new_zeros(())
            la = aux_loss(m, srep, T["aux_cls"][idx], T["aux_reg"][idx]) if a.rule_traces else lg.new_zeros(())
            loss = li + a.mdn_weight * lm + a.aux_weight * la
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot["intent"] += li.item() * len(idx); tot["mdn"] += lm.item() * len(idx); tot["aux"] += float(la) * len(idx)
        val = evaluate(cfg, m, E["validation"], data["validation"], actions, dims_t, dev)
        rec = {"epoch": epoch, **{f"train_{k}": v / len(order) for k, v in tot.items()}, **{f"val_{k}": v for k, v in val.items()
                                                                                          if not isinstance(v, dict)}}
        history.append(rec)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
        # The CLM and the MDN keep their own best epochs (val intent NLL, val MDN NLL).
        if val["intent_nll"] < best_intent:
            best_intent = val["intent_nll"]
            keep_intent = {k: copy.deepcopy(m[k].state_dict()) for k in INTENT_KEYS}
            keep_scale, epoch_intent = m["scale"].data.clone(), epoch
        if val["mdn_nll"] < best_mdn:
            best_mdn = val["mdn_nll"]
            keep_mdn, epoch_mdn = copy.deepcopy(m["mdn"].state_dict()), epoch
    for k in INTENT_KEYS:
        m[k].load_state_dict(keep_intent[k])
    m["scale"].data = keep_scale
    m["mdn"].load_state_dict(keep_mdn)
    torch.save({**{k: m[k].state_dict() for k in (*INTENT_KEYS, "mdn")}, "logit_scale": m["scale"].data,
                "actions": torch.as_tensor(actions_np), "cfg": cfg}, out / "best.pt")
    test = evaluate(cfg, m, E["test"], data["test"], actions, dims_t, dev, detail=True)
    vd = data["validation"]
    vl = evaluate(cfg, m, E["validation"], vd, actions, dims_t, dev, return_logits=True)
    vm = torch.as_tensor(vd["hint"]).sum(-1) > 1
    bias = calibrate(vl[vm], torch.as_tensor(vd["intent"]).long()[vm])
    test_cal = evaluate(cfg, m, E["test"], data["test"], actions, dims_t, dev, detail=True, bias=bias)
    ck = torch.load(out / "best.pt"); ck["calibration_bias"] = bias; torch.save(ck, out / "best.pt")
    (out / "result.json").write_text(json.dumps({"test": test, "test_calibrated": test_cal,
                                                "calibration_bias": bias.tolist(), "history": history, "epoch_intent": epoch_intent,
                                                "epoch_mdn": epoch_mdn, "cfg": cfg,
                                                "rows": {s: len(d["intent"]) for s, d in data.items()},
                                                "train_intent_counts": counts.tolist()}, indent=2))
    print(json.dumps(test, indent=2))


def calibrate(lg, it, iters=50):
    """[6] per-intent logit bias so that on these rows sum softmax(lg + b)[:, c] equals the count of intent c."""
    import torch
    b = torch.zeros(lg.shape[1])
    count = torch.bincount(it, minlength=lg.shape[1]).float()
    for _ in range(iters):
        mass = torch.softmax(lg + b, -1).sum(0)
        b = b - torch.where(count > 0, torch.log(mass.clamp_min(1e-6) / count.clamp_min(1.0)), torch.zeros_like(b))
        b = b - b[0]
    return b


def event_metrics(match, player, frame, truth, pred, prob, tol=TOLERANCE):
    """Per contact intent: frame recall / precision and +-tol-frame event recall / precision (a true event is found if
    the model picks that intent for the same player within tol frames, and vice versa), plus the count ratio
    sum(prob) / count, which is 1 when the model's sampled rate of the intent matches the rule's."""
    key = (match.astype(np.int64) * 22 + player) * 10 ** 7 + frame

    def found(src, dst):
        if len(dst) == 0 or len(src) == 0:
            return np.zeros(len(src), bool)
        dst = np.sort(dst)
        i = np.searchsorted(dst, src)
        hit = np.zeros(len(src), bool)
        for k in (i - 1, i):
            ok = (k >= 0) & (k < len(dst))
            d = np.where(ok, dst[np.clip(k, 0, len(dst) - 1)], -10 ** 18)
            hit |= ok & (d // 10 ** 7 == src // 10 ** 7) & (np.abs(d - src) <= tol)
        return hit

    res = {}
    for c in range(1, 6):
        t, p = key[truth == c], key[pred == c]
        if len(t) == 0:
            continue
        res[INTENTS[c]] = {"events": int(len(t)), "predicted": int(len(p)),
                           "recall": float(np.isin(t, p).mean()), "precision": float(np.isin(p, t).mean()) if len(p) else None,
                           "recall_1s": float(found(t, p).mean()), "precision_1s": float(found(p, t).mean()) if len(p) else None,
                           "count_ratio": float(prob[:, c].sum() / len(t))}
    return res


def evaluate(cfg, m, E, d, actions, dims_t, dev, detail=False, bias=None, return_logits=False):
    """bias: [6] calibration added to the intent logits (calibrate on validation)."""
    import torch
    for k in ("sh", "ah", "num", "aux", "mdn"):
        m[k].eval()
    lgs, nll, mode_err = [], [], []
    with torch.no_grad():
        for s in range(0, len(E), 8192):
            e = E[s:s + 8192].float()
            it = torch.as_tensor(d["intent"][s:s + 8192], device=dev, dtype=torch.long)
            hint = torch.as_tensor(d["hint"][s:s + 8192], device=dev)
            y = torch.as_tensor(d["action"][s:s + 8192], device=dev)
            num = torch.as_tensor(d["num"][s:s + 8192], device=dev)
            lg, cos, _ = intent_scores(cfg, m, e, actions, hint, num)
            lgs.append(lg.cpu())
            logit, mu, ls = m["mdn"](*mdn_inputs(cfg, m, e, lg, cos, hint, num), it)
            nll.append(mdn_nll(logit, mu, ls, y, dims_t[it]).cpu())
            top = mu[torch.arange(len(e)), logit.argmax(-1)]
            mode_err.append(((top - y).abs() * dims_t[it]).cpu())
    lg, nll, mode_err = torch.cat(lgs), torch.cat(nll), torch.cat(mode_err)
    if return_logits:
        return lg
    if bias is not None:
        lg = lg + bias
    it = torch.as_tensor(d["intent"]).long()
    multi = torch.as_tensor(d["hint"]).sum(-1) > 1
    lp = torch.log_softmax(lg[multi], -1)
    pred = lg.argmax(-1)
    prob = torch.softmax(lg, -1).numpy()
    res = {"intent_nll": float(-lp.gather(1, it[multi, None]).mean()), "mdn_nll": float(nll[it > 0].mean()),
           "intent_acc_ball_rows": float((pred[multi] == it[multi]).float().mean())}
    rec = [float((pred[multi & (it == c)] == c).float().mean()) for c in range(6) if (multi & (it == c)).any()]
    res["intent_macro_recall"] = float(np.mean(rec))
    ev = event_metrics(d["match"], d["player"], d["frame"], d["intent"], pred.numpy(), prob)
    res["event_recall_1s_mean"] = float(np.mean([v["recall_1s"] for k, v in ev.items() if k != "CONTROL"]))
    res["events"] = ev
    if detail:
        res["per_intent"] = {}
        for c in range(6):
            mm = multi & (it == c)
            sel = it == c
            if not sel.any():
                continue
            used = dims_t[c].cpu()
            res["per_intent"][INTENTS[c]] = {
                "rows": int(sel.sum()), "ball_rows": int(mm.sum()),
                "recall": float((pred[mm] == c).float().mean()) if mm.any() else None,
                "precision": float((it[multi & (pred == c)] == c).float().mean()) if (multi & (pred == c)).any() else None,
            }
            if c > 0:
                res["per_intent"][INTENTS[c]]["mdn_nll"] = float(nll[sel].mean())
                res["per_intent"][INTENTS[c]]["mode_mae"] = {CONTROLS[k]: round(float(mode_err[sel][:, k].mean()), 4)
                                                             for k in range(7) if used[k]}
    return res


# ---------------------------------------------------------------- tactic swap

def tactic(a):
    """Re-encode test ball rows with each tactic text; compare intent distributions and MDN controls."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(Path(a.run) / "best.pt", map_location=dev)
    cfg = ck["cfg"]
    m = build(cfg, None)
    for k in (*INTENT_KEYS, "mdn"):
        m[k].load_state_dict(ck[k]); m[k].to(dev).eval()
    m["scale"] = ck["logit_scale"]
    actions = ck["actions"].float().to(dev)
    enc = Encoder(a.url, batch=a.batch, threads=a.threads)
    rng = np.random.default_rng(0)
    rows, texts = [], {p: [] for p in TACTICS}
    for path in sorted(Path(a.traces).glob("*__03.npz")):
        with np.load(path) as z:
            t = {k: z[k] for k in z.files}
        ball = np.argwhere(t["hint"][..., 1:].any(-1) & t["on_pitch"] & (t["hint"].sum(-1) > 1))
        pick = ball[rng.choice(len(ball), min(a.per_match, len(ball)), replace=False)]
        feats = features(t, pick[:, 0], pick[:, 1])
        for (f, j), x in zip(pick, feats):
            true = str(t["plans"][j // 11])
            rows.append((path.stem, true, int(t["intent"][f, j]), t["hint"][f, j], t["action"][f, j], x))
            for p in TACTICS:
                texts[p].append(team_prefix(t, f, j // 11, p) + player_suffix(t, f, j))
    hint = torch.as_tensor(np.stack([r[3] for r in rows]), device=dev)
    num = torch.as_tensor(np.stack([r[5] for r in rows]), device=dev)
    label = np.array([r[2] for r in rows])
    true = np.array([TACTICS.index(r[1]) for r in rows])
    probs, mus = [], []
    with torch.no_grad():
        for p in TACTICS:
            e = torch.as_tensor(enc(texts[p])[0], device=dev).float()
            lg, cos, _ = intent_scores(cfg, m, e, actions, hint, num)
            probs.append(torch.softmax(lg, -1).cpu().numpy())
            logit, mu, _ = m["mdn"](*mdn_inputs(cfg, m, e, lg, cos, hint, num), torch.as_tensor(label, device=dev).long())
            mus.append(mu[torch.arange(len(e)), logit.argmax(-1)].cpu().numpy())
    probs, mus = np.stack(probs), np.stack(mus)          # [tactic, n, 6], [tactic, n, 7]
    n = len(rows)
    own = probs[true, np.arange(n)]
    res = {"rows": n, "acc_true_tactic": float((own.argmax(-1) == label).mean()),
           "acc_other_tactic": float(np.mean([(probs[k, i].argmax() == label[i]) for i in range(n) for k in range(5) if k != true[i]])),
           "nll_true_tactic": float(-np.log(own[np.arange(n), label] + 1e-9).mean()),
           "nll_other_tactic": float(np.mean([-np.log(probs[k, i, label[i]] + 1e-9) for i in range(n) for k in range(5) if k != true[i]])),
           "argmax_changed_frac": float(np.mean([(probs[:, i].argmax(-1) != probs[true[i], i].argmax()).any() for i in range(n)])),
           "mean_tv_vs_true": float(np.mean([0.5 * np.abs(probs[k, i] - own[i]).sum() for i in range(n) for k in range(5) if k != true[i]])),
           "mdn_mode_shift_l1": float(np.mean([np.abs(mus[k, i] - mus[true[i], i]).sum() for i in range(n) for k in range(5) if k != true[i]])),
           "intent_mix_by_prompt": {p: dict(zip(INTENTS, np.round(probs[k].mean(0), 4).tolist())) for k, p in enumerate(TACTICS)}}
    (Path(a.run) / "tactic_swap.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("embed", "bench", "train", "tactic"):
        p = sub.add_parser(name)
        p.add_argument("--url", default="http://127.0.0.1:8090/v1/embeddings")
        p.add_argument("--traces", default="Running_Labs/clm_mdn_10hz/traces")
        p.add_argument("--batch", type=int, default=64)
        p.add_argument("--threads", type=int, default=8)
        p.add_argument("--output", default="")
        if name == "embed":
            p.add_argument("--ball_every", type=int, default=2, help="ball-reachable rows every N frames (kicks always)")
            p.add_argument("--focus", type=int, default=0, help="only frames within +-N frames of a SHOT / CLEAR")
            p.add_argument("--prompt", default="v1", choices=("v1", "v2"), help="v2: exact numbers, history, shot geometry")
        if name == "train":
            p.add_argument("--data", default="Running_Labs/clm_mdn_10hz/emb")
            p.add_argument("--init_ckpt", default="Base/CLM/.cache/clm/CLM_v0.1-8B.pt")
            p.add_argument("--K", type=int, default=5)
            p.add_argument("--mdn_width", type=int, default=1024)
            p.add_argument("--epochs", type=int, default=15)
            p.add_argument("--train_batch", type=int, default=1024)
            p.add_argument("--lr_heads", type=float, default=1e-4)
            p.add_argument("--lr_mdn", type=float, default=1e-3)
            p.add_argument("--mdn_weight", type=float, default=0.1)
            p.add_argument("--class_power", type=float, default=0.5, help="intent class weight = (1/freq)^power")
            p.add_argument("--mdn_input", default="trunk", choices=("trunk", "head"), help="4096-d embedding or CLM head output")
            p.add_argument("--aux", default="softmax", choices=("softmax", "softmax_cos"))
            p.add_argument("--no_numeric", action="store_true", help="drop the exact simulator numbers from the MDN")
            p.add_argument("--clm_numeric", action="store_true", help="add exact numbers + time / history to the CLM state")
            p.add_argument("--rule_traces", default="", help="traces with the rule memory (--rule_state): auxiliary targets")
            p.add_argument("--aux_weight", type=float, default=0.1)
            p.add_argument("--augment", type=int, default=0, help="extra jittered copies of PASS / SHOT / CHALLENGE rows")
            p.add_argument("--aug_pos_m", type=float, default=0.3, help="position jitter (m, std) of the copies")
            p.add_argument("--aug_intents", default="2,3,5", help="intents whose rows get augmented copies")
            p.add_argument("--aug_emb", type=float, default=0.05, help="embedding jitter (x embedding std) of the copies")
            p.add_argument("--seed", type=int, default=0)
        if name == "tactic":
            p.add_argument("--run", default="Running_Labs/clm_mdn_10hz/run")
            p.add_argument("--per_match", type=int, default=200)
    a = ap.parse_args()
    {"embed": embed, "bench": bench, "train": train, "tactic": tactic}[a.command](a)


if __name__ == "__main__":
    main()
