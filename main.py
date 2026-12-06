#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [game ids]} with at most 10 ids, all under 25,000 visits.

How it works
------------
Each eligible game gets a breakout probability from a small logistic
regression fitted on the 12 public practice snapshots (2,325 eligible
games, 68 breakouts). The features are built to separate genuine,
sustained exponential growth from one-day spikes:

* robust growth: a log-linear slope after winsorising each day at 3x
  the game's median day (a spike day cannot fake a trend), plus the
  median log day-over-day growth -- flat-baseline games with one huge
  day score ~0 on both, while steady growers score ~0.15-0.25/day;
* level: median of the last 3 days (robust to a single spike day);
* staying power: share of visits that became favorites and average
  session length -- the simulation lets high-quality games keep
  growing, low-quality ones fade;
* age: young games are favoured (log age), with a small bonus for
  brand-new launches (age <= 4), whose only signal is quality;
* each feature is also measured relative to the snapshot's own
  median, so the score adapts to the week.

Two week-level rules, both read off the practice data:

* No-breakout weeks are recognisable from the platform itself: the
  median game's winsorised last-3-days total over its first-3-days
  total is 0.79-0.81 when nothing broke out, 0.90-1.41 when games
  did. Below 0.85 we answer with an empty list (an empty list is the
  only passing answer on such a week). Each game's days are capped
  at 3x its own median day first, so one spike game cannot fake a
  lively week -- and the median, not the total, is the gate, so even
  several spike games cannot move it.
* The list length adapts to the week's momentum, because the score
  divides by the longer of picks / breakouts: quiet weeks (few
  breakouts) want short lists, viral weeks want the full 10.

Deterministic: no randomness, ties broken by game id, so two runs
over the same snapshot write byte-identical output. Stdlib only,
runs in milliseconds on a 340-game snapshot (cap is 2 s).

Entry point: main.py at the repository root, run by Python 3.13.
For each test the grader mounts the case at /input/<id>.in and
expects the answer at /output/<id>.out; with two arguments the
program reads argv[1] and writes argv[2] instead (local testing).
"""

import json
import math
import os
import sys

# Logistic regression fitted on the 12 public practice snapshots.
# Features, in order: log_last3med, slope_w, g_med, fav10, sess10,
# log_age, spike, log_visits, accel, lastday_ratio, frac_up,
# slope_x_fav, slope_x_level, young, nnz, slope_rel, level_rel, gmed_rel.
MU = [4.699264, 0.009789, -0.004319, 0.524672, 1.389871, 3.651685,
      0.205903, 8.060291, 0.584716, 0.028252, 0.438388, 0.005328,
      0.061953, 0.127312, 0.852258, 0.006075, -0.10687, 0.003052]
SD = [1.531144, 0.073055, 0.113609, 0.29847, 0.774814, 1.480906,
      0.183199, 1.31499, 1.804933, 0.438973, 0.194476, 0.043863,
      0.40616, 0.333322, 0.287697, 0.069244, 1.531782, 0.111009]
W = [0.580886, 0.746655, 1.137763, 0.504594, 0.260184, -1.097983,
     -0.368087, 0.354434, 0.203869, 0.173059, -0.404177, 0.406329,
     2.220706, 0.476089, 0.583769, -2.523738, 0.370328, -0.550473]
B = -2.43008

GATE_MEDIAN = 0.85   # below this, the week looks like a no-breakout week
MIN_PROB = 0.05        # only games at least this likely are ever picked
# Cutoffs read off the 12 practice snapshots (see README): the median
# game's winsorised momentum is 0.79-0.81 on no-breakout weeks and
# 0.90+ when games broke out; the list-length bins sit at 1.10/1.25
# on the winsorised sum momentum.


def median(values):
    """Median like numpy's: average of the two middle values for even n."""
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return (vals[mid - 1] + vals[mid]) / 2.0


def _med3(segment):
    """Median of the nonzero values in a short slice of daily visits."""
    vals = [v for v in segment if v > 0]
    return median(vals) if vals else 0.0


def game_features(game):
    """The 15 per-game features (the last 3 need the snapshot context)."""
    daily = [float(v) for v in game.get("daily_visits", [])]
    visits = float(game.get("visits", 0))
    fav = (float(game.get("favorites", 0)) / visits) if visits > 0 else 0.0
    session = float(game.get("avg_session_min", 0))
    age = int(game.get("days_since_release", 1))

    # Median log day-over-day growth over consecutive nonzero pairs.
    ratios = [math.log(b / a) for a, b in zip(daily, daily[1:])
              if a > 0 and b > 0]
    g_med = median(ratios) if ratios else 0.0
    frac_up = (sum(1 for r in ratios if r > 0.02) / len(ratios)) if ratios else 0.0

    # Winsorised log-linear slope: cap each day at 3x the game's median
    # day so one spike day cannot fake a trend, then regress log visits
    # on day index over the nonzero days.
    nonzero = [v for v in daily if v > 0]
    med = median(nonzero) if nonzero else 0.0
    capped = [min(v, 3.0 * med) if med else v for v in daily]
    xs, ys = [], []
    for i, v in enumerate(capped):
        if v > 0:
            xs.append(float(i))
            ys.append(math.log(v))
    slope_w = 0.0
    if len(xs) >= 4:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den:
            slope_w = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den

    last3med = _med3(daily[-3:])
    prev3med = _med3(daily[-6:-3])
    total = sum(daily)
    spike = (max(daily) / total) if total > 0 else 0.0
    log_last3med = math.log1p(last3med)

    return {
        "log_last3med": log_last3med,
        "slope_w": slope_w,
        "g_med": g_med,
        "fav10": fav * 10.0,
        "sess10": session / 10.0,
        "log_age": math.log1p(age),
        "spike": spike,
        "log_visits": math.log1p(visits),
        "accel": math.log((last3med + 1.0) / (prev3med + 1.0)),
        "lastday_ratio": math.log1p(daily[-1]) - log_last3med if daily else 0.0,
        "frac_up": frac_up,
        "slope_x_fav": slope_w * fav * 10.0,
        "slope_x_level": slope_w * log_last3med,
        "young": 1.0 if age <= 4 else 0.0,
        "nnz": len(nonzero) / 14.0,
    }


def breakout_prob(feats, ctx):
    """Logistic probability, with the 3 snapshot-relative features."""
    x = [
        feats["log_last3med"],
        feats["slope_w"],
        feats["g_med"],
        feats["fav10"],
        feats["sess10"],
        feats["log_age"],
        feats["spike"],
        feats["log_visits"],
        feats["accel"],
        feats["lastday_ratio"],
        feats["frac_up"],
        feats["slope_x_fav"],
        feats["slope_x_level"],
        feats["young"],
        feats["nnz"],
        feats["slope_w"] - ctx["med_slope"],
        feats["log_last3med"] - ctx["med_level"],
        feats["g_med"] - ctx["med_gmed"],
    ]
    z = B
    for xi, mu, sd, wi in zip(x, MU, SD, W):
        z += ((xi - mu) / sd) * wi
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _capped(daily):
    """Daily visits with each day capped at 3x the game's median day,
    so one spike day cannot fake a trend."""
    nonzero = [v for v in daily if v > 0]
    med = median(nonzero) if nonzero else 0.0
    return [min(v, 3.0 * med) if med else v for v in daily]


def platform_momentum(games):
    """(median_game_ratio, sum_ratio): winsorised last-3-days over
    first-3-days, per game and in total. The median is the gate: it is
    0.79-0.81 on weeks where nothing broke out and 0.90-1.41 where
    games did, and a few spike games cannot move a median. The sum
    ratio sets the list length (quiet 1.04-1.11, normal 1.13-1.20,
    viral 1.38-1.70 on the practice snapshots)."""
    ratios = []
    first_total = 0.0
    last_total = 0.0
    for game in games:
        daily = [float(v) for v in game.get("daily_visits", [])]
        if not daily:
            continue
        capped = _capped(daily)
        first = sum(capped[:3])
        last = sum(capped[-3:])
        if first > 0:
            ratios.append(last / first)
        first_total += first
        last_total += last
    med = median(ratios) if ratios else 1.0
    total = (last_total / first_total) if first_total else 1.0
    return med, total


def rank(snapshot):
    games = snapshot.get("games", [])
    eligible = [g for g in games if float(g.get("visits", 0)) < 25000]

    med_momentum, sum_momentum = platform_momentum(games)
    if med_momentum < GATE_MEDIAN:
        return []  # a week where nothing breaks out: empty is the only pass

    # Snapshot medians over eligible games, for the relative features.
    feats = [game_features(g) for g in eligible]
    ctx = {
        "med_slope": median([f["slope_w"] for f in feats]),
        "med_level": median([f["log_last3med"] for f in feats]),
        "med_gmed": median([f["g_med"] for f in feats]),
    }
    scored = []
    for game, f in zip(eligible, feats):
        p = breakout_prob(f, ctx)
        if p >= MIN_PROB:
            scored.append((p, str(game["id"])))
    # Highest probability first; game id breaks ties deterministically.
    scored.sort(key=lambda t: (-t[0], t[1]))

    if sum_momentum < 1.10:
        max_picks = 3    # quiet week: only 2-4 breakouts exist
    elif sum_momentum < 1.25:
        max_picks = 6    # normal week: 4-8 breakouts
    else:
        max_picks = 10   # viral week: 11-18 breakouts
    return [gid for _, gid in scored[:max_picks]]


def resolve_paths(argv):
    """(input_path, output_path) for this run."""
    if len(argv) >= 3:
        return argv[1], argv[2]
    input_dir = "/input"
    if os.path.isdir(input_dir):
        ins = sorted(f for f in os.listdir(input_dir) if f.endswith(".in"))
        if ins:
            case = ins[0][:-3]
            os.makedirs("/output", exist_ok=True)
            return os.path.join(input_dir, ins[0]), "/output/%s.out" % case
    return None, None  # fall back to stdin/stdout


def main(argv):
    in_path, out_path = resolve_paths(argv)
    if in_path is not None:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
    else:
        snapshot = json.load(sys.stdin)
    answer = json.dumps({"ranked": rank(snapshot)}) + "\n"
    if out_path is not None:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(answer)
    else:
        sys.stdout.write(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
