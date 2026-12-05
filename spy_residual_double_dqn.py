#!/usr/bin/env python3
"""Simple, self-contained Residual Double DQN for SPY timing (stdlib only).

Design derived from first principles + pre-2008 (2000-2007) diagnostics:
- Strictly causal t-1 features: bounded vol-scaled 50/200 and 20/200 trend
  using conservative vol v_eff = max(20d realized vol, ^VIX/100). Bounding via
  tanh prevents calm-bull extrapolation humps; VIX spikes shrink exposure fast.
- Next-open fills at O_t, 10 bps fee on actual drifted turnover, daily ^IRX
  T-bill cash yield, continuous 2008-2024 walk-forward rollout (no fold resets).
- Bi-weekly (10d) cadence with overlapping 10d training transitions strictly
  ending < fold_start, GAMMA=0.80 (~50d horizon), 5 exposure levels {0..1}.
- Half-Kelly utility reward: 100 * (R_log_ex - 0.5 * LAMBDA * RV_10d), LAMBDA=1.
- Paired 5x5 counterfactual Residual Double DQN with causal GLS inverse-variance
  TD weighting (equalizing Fisher info across calm & crash regimes), 5 seeds.
"""
import os
import tempfile
import datetime, json, math, os, random, statistics, urllib.request

LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
N_ACT, STEP_DAYS, FEE, GAMMA, LAMBDA = len(LEVELS), 10, 0.001, 0.80, 1.0
SEEDS = (0, 1, 2, 3, 4)
FOLD_YEARS = (2008, 2010, 2012, 2014, 2016, 2018, 2020, 2022, 2025)
CACHE_SPY = os.path.join(tempfile.gettempdir(), "spy_irx_2000_2024.json")
CACHE_VIX = os.path.join(tempfile.gettempdir(), "vix_2000_2024.json")


def fetch_series(symbol):
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?"
        "period1=946684800&period2=1735689600&interval=1d"
    )
    res = json.loads(
        urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
            timeout=20,
        ).read()
    )["chart"]["result"][0]
    q, adj = (
        res["indicators"]["quote"][0],
        res["indicators"].get("adjclose", [{}])[0].get("adjclose"),
    )
    out = {}
    for i, ts in enumerate(res["timestamp"]):
        o, c = q["open"][i], q["close"][i]
        if o and c and o > 0 and c > 0:
            day = datetime.datetime.fromtimestamp(
                ts, datetime.timezone.utc
            ).strftime("%Y-%m-%d")
            ratio = (adj[i] / c) if (adj and adj[i] is not None) else 1.0
            out[day] = (o * ratio, c * ratio)
    return out


def load_market():
    raw = (
        json.load(open(CACHE_SPY))
        if os.path.exists(CACHE_SPY)
        else {"spy": fetch_series("SPY"), "irx": fetch_series("%5EIRX")}
    )
    if not os.path.exists(CACHE_SPY):
        json.dump(raw, open(CACHE_SPY, "w"))
    vix_map = (
        json.load(open(CACHE_VIX))
        if os.path.exists(CACHE_VIX)
        else {d: v[1] for d, v in fetch_series("%5EVIX").items()}
    )
    if not os.path.exists(CACHE_VIX):
        json.dump(vix_map, open(CACHE_VIX, "w"))
    dates, opens, closes, rfs, vixs, last_irx, last_vix = (
        sorted(raw["spy"]),
        [],
        [],
        [],
        [],
        0.0,
        20.0,
    )
    for d in dates:
        o, c = raw["spy"][d]
        last_irx = max(0.0, raw["irx"][d][1]) if d in raw["irx"] else last_irx
        last_vix = vix_map[d] if d in vix_map else last_vix
        opens.append(o)
        closes.append(c)
        rfs.append((last_irx / 100.0) / 252.0)
        vixs.append(last_vix)
    return dates, opens, closes, rfs, vixs


def build_features(closes, vixs):
    """Two strictly causal, bounded vol-normalized trend features at close t."""
    n = len(closes)
    lret = [0.0] + [math.log(closes[t] / closes[t - 1]) for t in range(1, n)]
    feats, veffs, smas = (
        [None] * n,
        [0.16] * n,
        {w: [0.0] * n for w in (5, 20, 50, 200)},
    )
    for t in range(200, n):
        for w, arr in smas.items():
            arr[t] = sum(closes[t - w + 1 : t + 1]) / w
        v20 = max(
            0.08,
            math.sqrt(sum(x * x for x in lret[t - 19 : t + 1]) / 20.0)
            * math.sqrt(252.0),
        )
        v_eff = max(v20, vixs[t] / 100.0)
        veffs[t] = v_eff
        feats[t] = [
            math.tanh(math.log(smas[50][t] / smas[200][t]) / (0.25 * v_eff)),
            math.tanh(math.log(smas[20][t] / smas[200][t]) / (0.35 * v_eff)),
        ]
    return feats, veffs, smas


def step_return(w_old, w_new, prev_c, open_t, close_t, rf_t, rebalance=True, fee=FEE):
    """Next-open fill: overnight on w_old, fee on actual turnover at open_t, intraday on w_new."""
    v_open = w_old * (open_t / prev_c) + (1.0 - w_old)
    w_pre = (w_old * (open_t / prev_c)) / v_open
    turn, w_eff = (abs(w_new - w_pre), w_new) if rebalance else (0.0, w_pre)
    intra = w_eff * (close_t / open_t) + (1.0 - w_eff) * (1.0 + rf_t)
    return v_open * (1.0 - fee * turn) * intra - 1.0, (w_eff * (close_t / open_t)) / intra


class ResQNet:
    """Residual Q-net: Q(f, pos, a) = W_lin[a]@f + W2[a]@tanh(W1@f+b1) + b2[a] + W_pos[pos][a]."""

    def __init__(self, d_in=2, hidden=8, n_act=N_ACT, seed=0):
        rng = random.Random(seed)
        s1, s2 = math.sqrt(1.0 / d_in), math.sqrt(0.1 / hidden)
        self.wlin = [[rng.gauss(0, 0.02) for _ in range(d_in)] for _ in range(n_act)]
        self.w1 = [[rng.gauss(0, s1) for _ in range(d_in)] for _ in range(hidden)]
        self.b1, self.b2 = [[0.0] * hidden], [[0.0] * n_act]
        self.w2 = [[rng.gauss(0, s2) for _ in range(hidden)] for _ in range(n_act)]
        self.wp = [[0.0] * n_act for _ in range(n_act)]
        self.params = (self.wlin, self.w1, self.b1, self.w2, self.b2, self.wp)
        self.m, self.v, self.t = self._zeros(), self._zeros(), 0

    def _zeros(self):
        return tuple([[0.0] * len(r) for r in p] for p in self.params)

    def copy_from(self, other, tau=1.0):
        for dst, src in zip(self.params, other.params):
            for j in range(len(dst)):
                for i in range(len(dst[j])):
                    dst[j][i] = (1.0 - tau) * dst[j][i] + tau * src[j][i]

    def base_q(self, f):
        h = [
            math.tanh(b + sum(w * xi for w, xi in zip(row, f)))
            for row, b in zip(self.w1, self.b1[0])
        ]
        return (
            [
                b
                + sum(wl * xi for wl, xi in zip(rl, f))
                + sum(w * hj for w, hj in zip(r2, h))
                for rl, r2, b in zip(self.wlin, self.w2, self.b2[0])
            ],
            h,
        )

    def q_values(self, f, pos):
        q0, _ = self.base_q(f)
        return [q0[a] + self.wp[pos][a] for a in range(N_ACT)]

    def adam_step(self, grads, lr=5e-3, wd=2e-2):
        self.t += 1
        b1c, b2c = 1.0 - 0.9 ** self.t, 1.0 - 0.999 ** self.t
        for p, g, m, v, dec in zip(
            self.params,
            grads,
            self.m,
            self.v,
            (wd * 0.25, wd * 2.0, 0.0, wd * 2.0, 0.0, wd * 0.1),
        ):
            for j in range(len(p)):
                for i in range(len(p[j])):
                    gi = max(-5.0, min(5.0, g[j][i]))
                    m[j][i] = 0.9 * m[j][i] + 0.1 * gi
                    v[j][i] = 0.999 * v[j][i] + 0.001 * gi * gi
                    p[j][i] -= lr * (
                        dec * p[j][i]
                        + (m[j][i] / b1c) / (math.sqrt(v[j][i] / b2c) + 1e-8)
                    )


def train_double_dqn(trans, seed, steps=800, batch=32, lr=5e-3, tau=0.05):
    """Paired counterfactual Double DQN with causal GLS inverse-variance TD weighting."""
    rng, online, target = (
        random.Random(seed + 1000),
        ResQNet(seed=seed),
        ResQNet(seed=seed),
    )
    target.copy_from(online, 1.0)
    n_tr, inv_b = len(trans), 1.0 / (batch * N_ACT * N_ACT)
    for st in range(steps):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * st / steps))
        gwlin, gw1, gb1, gw2, gb2, gwp = online._zeros()
        for _ in range(batch):
            f_old, f_new, rew, w_gls = trans[rng.randrange(n_tr)]
            qo_next, _ = online.base_q(f_new)
            qt_next, _ = target.base_q(f_new)
            v_next = [
                qt_next[bp] + target.wp[a][bp]
                for a in range(N_ACT)
                for bp in [
                    max(range(N_ACT), key=lambda ap: qo_next[ap] + online.wp[a][ap])
                ]
            ]
            q0, h = online.base_q(f_old)
            dq_a = [0.0] * N_ACT
            for io in range(N_ACT):
                w_io, gw_io, rew_io = online.wp[io], gwp[io], rew[io]
                for a in range(N_ACT):
                    dq = (
                        w_gls
                        * max(
                            -20.0,
                            min(20.0, (q0[a] + w_io[a]) - (rew_io[a] + GAMMA * v_next[a])),
                        )
                        * inv_b
                    )
                    dq_a[a] += dq
                    gw_io[a] += dq
            dh_tot = [0.0] * len(h)
            for a, da in enumerate(dq_a):
                gb2[0][a] += da
                for i, xi in enumerate(f_old):
                    gwlin[a][i] += da * xi
                for j, hj in enumerate(h):
                    gw2[a][j] += da * hj
                    dh_tot[j] += da * online.w2[a][j]
            for j, hj in enumerate(h):
                dh = dh_tot[j] * (1.0 - hj * hj)
                gb1[0][j] += dh
                for i, xi in enumerate(f_old):
                    gw1[j][i] += dh * xi
        online.adam_step((gwlin, gw1, gb1, gw2, gb2, gwp), lr=cur_lr)
        target.copy_from(online, tau)
    return online


def rollout(idxs, policy_fn, opens, closes, rfs, cadence=1):
    """Continuous portfolio simulation starting in cash before day 0 (no boundary resets)."""
    pos, w, rets, expos, n_trades = 0, 0.0, [], [], 0
    for step_i, t in enumerate(idxs):
        new_pos = policy_fn(t, pos) if (step_i % cadence == 0) else pos
        traded = new_pos != pos
        r_t, w = step_return(
            w,
            LEVELS[new_pos],
            closes[t - 1],
            opens[t],
            closes[t],
            rfs[t],
            rebalance=traded,
        )
        n_trades += int(traded)
        pos = new_pos
        rets.append(r_t)
        expos.append(w)
    return rets, expos, n_trades


def eval_metrics(rets, rfs, trades, expos):
    eq, peak, max_dd = 1.0, 1.0, 0.0
    for r in rets:
        eq *= 1.0 + r
        peak = max(peak, eq)
        max_dd = min(max_dd, eq / peak - 1.0)
    ex = [r - rf for r, rf in zip(rets, rfs)]
    ex_std = statistics.stdev(ex)
    return dict(
        cagr=eq ** (252.0 / len(rets)) - 1.0,
        vol=statistics.stdev(rets) * math.sqrt(252.0),
        sharpe=(statistics.mean(ex) / ex_std * math.sqrt(252.0)) if ex_std > 1e-12 else 0.0,
        mdd=max_dd,
        trades=trades,
        expo=statistics.mean(expos),
    )


def block_bootstrap_sharpe_diff(rets_a, rets_b, rfs, block=20, n_boot=1000, seed=42):
    rng, n, nb = random.Random(seed), len(rfs), (len(rfs) + block - 1) // block
    ex_a = [a - rf for a, rf in zip(rets_a, rfs)]
    ex_b = [b - rf for b, rf in zip(rets_b, rfs)]
    diffs = []
    for _ in range(n_boot):
        sa, sb = [], []
        for _ in range(nb):
            st = rng.randrange(0, n - block + 1)
            sa.extend(ex_a[st : st + block])
            sb.extend(ex_b[st : st + block])
        sa, sb = sa[:n], sb[:n]
        diffs.append(
            (statistics.mean(sa) / statistics.stdev(sa) - statistics.mean(sb) / statistics.stdev(sb))
            * math.sqrt(252.0)
        )
    diffs.sort()
    return (
        diffs[int(0.025 * n_boot)],
        diffs[int(0.975 * n_boot)],
        sum(d > 0 for d in diffs) / n_boot,
    )


def main():
    dates, opens, closes, rfs, vixs = load_market()
    feats, veffs, smas = build_features(closes, vixs)
    n, trans_by_t = len(dates), {}
    for t in range(201, n - STEP_DAYS + 1):
        w_gls = min(2.0, max(0.15, (0.16 / veffs[t - 1]) ** 2))
        rew = [[0.0] * N_ACT for _ in range(N_ACT)]
        for io, wo in enumerate(LEVELS):
            for inew, wn in enumerate(LEVELS):
                w, r_log_ex, rv = wo, 0.0, 0.0
                for k in range(STEP_DAYS):
                    d = t + k
                    ret, w = step_return(
                        w,
                        wn,
                        closes[d - 1],
                        opens[d],
                        closes[d],
                        rfs[d],
                        rebalance=(k == 0 and inew != io),
                    )
                    r_log_ex += math.log((1.0 + ret) / (1.0 + rfs[d]))
                    rv += (ret - rfs[d]) ** 2
                rew[io][inew] = 100.0 * (r_log_ex - 0.5 * LAMBDA * rv)
        trans_by_t[t] = (feats[t - 1], feats[t + STEP_DAYS - 1], rew, w_gls)

    oos_idx = [t for t in range(201, n) if dates[t] >= "2008-01-01"]
    day_ens, fold_spans = {}, []
    for f_i in range(len(FOLD_YEARS) - 1):
        y0, y1 = FOLD_YEARS[f_i], FOLD_YEARS[f_i + 1]
        train_tr = [
            trans_by_t[t]
            for t in trans_by_t
            if dates[t + STEP_DAYS - 1] < f"{y0}-01-01"
        ]
        ens = [train_double_dqn(train_tr, seed=s + 10 * f_i) for s in SEEDS]
        f_days = [t for t in oos_idx if f"{y0}-01-01" <= dates[t] < f"{y1}-01-01"]
        for t in f_days:
            day_ens[t] = ens
        fold_spans.append(
            (f"{y0}-{y1 - 1}", oos_idx.index(f_days[0]), oos_idx.index(f_days[-1]) + 1)
        )

    dqn_policy = lambda t, pos: max(
        range(N_ACT),
        key=[
            sum(net.q_values(feats[t - 1], pos)[a] for net in day_ens[t])
            for a in range(N_ACT)
        ].__getitem__,
    )
    oos_rfs = [rfs[t] for t in oos_idx]
    results = {
        "DQN-v2-Ens": rollout(
            oos_idx, dqn_policy, opens, closes, rfs, cadence=STEP_DAYS
        ),
        "Buy&Hold": rollout(
            oos_idx, lambda t, pos: N_ACT - 1, opens, closes, rfs
        ),
        "MA(50/200)": rollout(
            oos_idx,
            lambda t, pos: (N_ACT - 1) if smas[50][t - 1] > smas[200][t - 1] else 0,
            opens,
            closes,
            rfs,
        ),
        "MA(5/20)": rollout(
            oos_idx,
            lambda t, pos: (N_ACT - 1) if smas[5][t - 1] > smas[20][t - 1] else 0,
            opens,
            closes,
            rfs,
        ),
    }
    seed_sh = [
        eval_metrics(
            rollout(
                oos_idx,
                lambda t, pos, k=k: max(
                    range(N_ACT),
                    key=day_ens[t][k].q_values(feats[t - 1], pos).__getitem__,
                ),
                opens,
                closes,
                rfs,
                cadence=STEP_DAYS,
            )[0],
            oos_rfs,
            0,
            [0.0],
        )["sharpe"]
        for k in range(len(SEEDS))
    ]
    p_trade, rand_stats = results["DQN-v2-Ens"][2] / len(oos_idx), []
    for rseed in range(50):
        rng = random.Random(rseed + 777)
        rr, re, rt = rollout(
            oos_idx,
            lambda t, pos, r=rng: r.choice([k for k in range(N_ACT) if k != pos])
            if r.random() < p_trade
            else pos,
            opens,
            closes,
            rfs,
        )
        rand_stats.append(eval_metrics(rr, oos_rfs, rt, re))

    print(
        f"SPY Walk-Forward OOS ({dates[oos_idx[0]]} to {dates[oos_idx[-1]]}, "
        f"{len(oos_idx)} days, fee={FEE*1e4:.0f}bps, T-bill cash)"
    )
    print(
        f"{'Strategy':<14} {'CAGR':>8} {'Vol':>8} {'ExSharpe':>9} "
        f"{'MaxDD':>8} {'Trades':>7} {'AvgExpo':>8}"
    )
    for name, (rr, re, rt) in results.items():
        m = eval_metrics(rr, oos_rfs, rt, re)
        print(
            f"{name:<14} {m['cagr']*100:7.2f}% {m['vol']*100:7.2f}% "
            f"{m['sharpe']:9.3f} {m['mdd']*100:7.2f}% {m['trades']:7d} {m['expo']*100:7.1f}%"
        )
    rm = {k: statistics.mean(d[k] for d in rand_stats) for k in rand_stats[0]}
    print(
        f"{'Random-TM(50)':<14} {rm['cagr']*100:7.2f}% {rm['vol']*100:7.2f}% "
        f"{rm['sharpe']:9.3f} {rm['mdd']*100:7.2f}% {rm['trades']:7.1f} {rm['expo']*100:7.1f}%"
    )
    print(
        f"Per-seed ExSharpe (5 seeds): min={min(seed_sh):.3f}, "
        f"med={statistics.median(seed_sh):.3f}, max={max(seed_sh):.3f}, "
        f"all={[round(x, 3) for x in seed_sh]}"
    )
    for bench in ("Buy&Hold", "MA(50/200)"):
        lo, hi, p_gt = block_bootstrap_sharpe_diff(
            results["DQN-v2-Ens"][0], results[bench][0], oos_rfs
        )
        print(
            f"Paired 20d Block-Bootstrap (DQN-v2 - {bench} ExSharpe): "
            f"95% CI [{lo:+.3f}, {hi:+.3f}], P(DQN>{bench})={p_gt:.3f}"
        )
    print("\nPer-Fold OOS Breakdown (ExSharpe / MaxDD / AvgExpo):")
    for label, i0, i1 in fold_spans:
        md = eval_metrics(
            results["DQN-v2-Ens"][0][i0:i1],
            oos_rfs[i0:i1],
            0,
            results["DQN-v2-Ens"][1][i0:i1],
        )
        mb = eval_metrics(
            results["Buy&Hold"][0][i0:i1],
            oos_rfs[i0:i1],
            0,
            results["Buy&Hold"][1][i0:i1],
        )
        mm = eval_metrics(
            results["MA(50/200)"][0][i0:i1],
            oos_rfs[i0:i1],
            0,
            results["MA(50/200)"][1][i0:i1],
        )
        print(
            f"  {label}: DQN={md['sharpe']:+.3f} (MDD {md['mdd']*100:6.2f}%, "
            f"Exp {md['expo']*100:4.0f}%) | B&H={mb['sharpe']:+.3f} "
            f"(MDD {mb['mdd']*100:6.2f}%) | MA50/200={mm['sharpe']:+.3f} "
            f"(MDD {mm['mdd']*100:6.2f}%)"
        )


if __name__ == "__main__":
    main()
