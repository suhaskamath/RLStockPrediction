"""Tune on 2018–19, freeze shared settings, train final seeds and evaluate saved weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import torch

from market import (BASE_FEE, FEATURES, PERIODS, TICKERS, TRAIN_END, TRAIN_START, VAL_END,
                    add_features, baselines, fingerprint, metrics, period, quotes, run_policy)
from model import (AWARE, BATCH, DOUBLE, METHODS, TARGET_EVERY, TAU, WIDTH, Setting, Trader,
                   checkpoint_name, fit, policy, q_values)

# (lr, gamma, downside_penalty)
GRID = (
    (0.001, 0.50, 0.5),
    (0.001, 0.50, 1.5),
    (0.001, 0.80, 0.5),
    (0.001, 0.80, 1.5),
    (0.0003, 0.95, 1.0),
)
CHECKS = (1000, 2500)
TUNE_SEEDS = (100, 101, 102, 103, 104)
PANELS = {"primary": list(range(10)), "repeat": list(range(10, 20))}
FEES = (0.0, BASE_FEE, 0.005)
HERE = Path(__file__).resolve().parent


def save_json(path, value):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    staging.replace(path)


def run_jobs(fn, jobs, workers):
    if workers == 1:
        yield from map(fn, jobs)
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            yield from pool.map(fn, jobs)


def development(cache):
    raw = quotes("SPY", TRAIN_START, "2020-01-01", cache)
    frame = add_features(raw)
    return (period(frame, TRAIN_START, TRAIN_END), period(frame, "2018-01-01", VAL_END),
            fingerprint(raw))


def tune_one(task, train, val):
    method, lr, gamma, downside_penalty, seed = task
    rows = []
    for steps, net in fit(method, BASE_FEE, train, lr, gamma, CHECKS, seed,
                          downside_penalty=downside_penalty):
        path = run_policy(val, policy(q_values(net, val)), BASE_FEE)
        rows.append(dict(method=method, seed=seed, lr=lr, gamma=gamma,
                         downside_penalty=downside_penalty, steps=steps, **metrics(path)))
    return rows


def tune(out, cache, workers):
    train, val, data_hash = development(cache)
    jobs = [(m, lr, g, dp, seed) for m in METHODS for lr, g, dp in GRID for seed in TUNE_SEEDS]
    rows = []
    for part in run_jobs(partial(tune_one, train=train, val=val), jobs, workers):
        rows.extend(part)
    trials = pd.DataFrame(rows)
    trials.to_csv(out / "validation_trials.csv", index=False)
    keys = ["lr", "gamma", "downside_penalty", "steps"]
    by_method = trials.groupby(keys + ["method"])[["sharpe", "trades"]].median()
    board = by_method.groupby(keys).mean().reset_index().sort_values(
        ["sharpe", "trades", "steps", "lr", "gamma", "downside_penalty"],
        ascending=[False, True, True, True, True, True],
    )
    board.to_csv(out / "validation_grid.csv", index=False)
    best = board.iloc[0]
    setting = Setting(float(best.lr), float(best.gamma), int(best.steps), float(best.downside_penalty))
    frozen = dict(setting=asdict(setting), features=list(FEATURES), base_fee=BASE_FEE,
                  seed_panels=PANELS, tune_seeds=TUNE_SEEDS, methods=METHODS,
                  grid=[list(x) for x in GRID], checkpoints=CHECKS, cash_rate=0,
                  hidden=WIDTH, batch=BATCH, target_every=TARGET_EVERY, tau=TAU, fees=FEES,
                  primary_model=AWARE, primary_learned_comparator=DOUBLE, periods=PERIODS,
                  tickers=TICKERS, train_days=[str(train.days[0].date()), str(train.days[-1].date())],
                  validation_days=[str(val.days[0].date()), str(val.days[-1].date())],
                  development_data_sha256=data_hash, numpy=np.__version__, pandas=pd.__version__,
                  torch=str(torch.__version__), python=platform.python_version(),
                  rule="Maximize the equal-weight average of the three methods' median validation "
                       "Sharpe over seeds 100–104. Break ties by lower median trades, fewer steps, "
                       "lower learning rate, lower gamma, and lower downside penalty.")
    save_json(out / "frozen.json", frozen)
    print(board.to_string(index=False), flush=True)
    print(f"Frozen setting: {setting}", flush=True)


def read_frozen(out):
    path = out / "frozen.json"
    if not path.exists():
        raise ValueError(f"Run tune first or use a directory containing the published freeze: {path}")
    return json.loads(path.read_text())


def train_one(task, train, setting, out):
    method, cost, seed = task
    weights = out / "models" / checkpoint_name(method, cost, seed)
    for _, net in fit(method, cost, train, setting.lr, setting.gamma, (setting.steps,), seed,
                      downside_penalty=setting.downside_penalty):
        temp = weights.with_suffix(".tmp")
        torch.save(net.state_dict(), temp)
        temp.replace(weights)
    return weights.name


def train_final(out, cache, workers):
    frozen = read_frozen(out)
    train, _, data_hash = development(cache)
    if data_hash != frozen["development_data_sha256"]:
        raise ValueError("Training quotes differ from the frozen data. Use the original cache or "
                         "run a fresh tune and train in another output directory.")
    (out / "models").mkdir(exist_ok=True)
    jobs = [(m, cost, seed) for cost in frozen["fees"] for m in methods_at(cost, frozen)
            for seeds in frozen["seed_panels"].values() for seed in seeds]
    worker = partial(train_one, train=train, setting=Setting(**frozen["setting"]), out=out)
    for count, _ in enumerate(run_jobs(worker, jobs, workers), 1):
        if count % 20 == 0 or count == len(jobs):
            print(f"Trained {count}/{len(jobs)} final models", flush=True)
    names = [checkpoint_name(*job) for job in jobs]
    save_json(out / "model_manifest.json", {
        "frozen_sha256": digest(out / "frozen.json"),
        "weights": {name: digest(out / "models" / name) for name in names},
    })


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_weights(out, frozen):
    manifest = json.loads((out / "model_manifest.json").read_text())
    if manifest["frozen_sha256"] != digest(out / "frozen.json"):
        raise ValueError("The weights belong to a different frozen configuration. Run train.")
    for cost in frozen["fees"]:
        for method in methods_at(cost, frozen):
            for panel in frozen["seed_panels"].values():
                for seed in panel:
                    name = checkpoint_name(method, cost, seed)
                    if digest(out / "models" / name) != manifest["weights"].get(name):
                        raise ValueError(f"Checkpoint checksum failed: {name}")


def methods_at(cost, frozen):
    return frozen["methods"] if cost == frozen["base_fee"] else [frozen["primary_model"]]


def saved_nets(out, method, cost, seeds):
    nets = []
    for seed in seeds:
        net = Trader(method, cost)
        path = out / "models" / checkpoint_name(method, cost, seed)
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if not torch.equal(net.fees, weights["fees"]):
            raise ValueError(f"Wrong fee in {path}")
        net.load_state_dict(weights)
        nets.append(net.eval())
    return nets


def evaluate(out, cache):
    frozen = read_frozen(out)
    verify_weights(out, frozen)
    rows, daily, sources = [], [], {}
    for ticker in frozen["tickers"]:
        raw = quotes(ticker, "2019-01-01", "2026-01-01", cache)
        sources[ticker] = fingerprint(raw)
        frame = add_features(raw)
        for label, (start, end) in frozen["periods"].items():
            market = period(frame, start, end)
            for cost in frozen["fees"] if ticker == "SPY" else [frozen["base_fee"]]:
                def record(method, group, sid, path, save_daily=False):
                    key = dict(ticker=ticker, period=label, fee=cost, method=method, group=group, seed=sid)
                    rows.append(dict(**key, **metrics(path)))
                    if save_daily:
                        daily.append(path.reset_index().assign(**key))

                for name, choices in baselines(market, None).items():
                    record(name, "benchmark", -1, run_policy(market, choices, cost), True)
                for seed in range(20):
                    choices = baselines(market, seed)["Random"]
                    record("Random", "single", seed, run_policy(market, choices, cost))
                for method in methods_at(cost, frozen):
                    for panel, seeds in frozen["seed_panels"].items():
                        values = []
                        for seed, net in zip(seeds, saved_nets(out, method, cost, seeds)):
                            q = q_values(net, market)
                            values.append(q)
                            record(method, "single", seed, run_policy(market, policy(q), cost))
                        choices = policy(np.mean(values, axis=0))
                        record(method, panel, -1, run_policy(market, choices, cost), True)
        print(f"Evaluated {ticker}", flush=True)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.concat(daily, ignore_index=True).to_csv(out / "daily.csv.gz", index=False, compression="gzip")
    save_json(out / "evaluation_data_sha256.json", sources)
    from summarize import summarize
    summarize(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["tune", "train", "evaluate", "all"])
    p.add_argument("--out", type=Path, default=HERE / "work")
    p.add_argument("--cache", type=Path, default=HERE / "cache")
    p.add_argument("--jobs", type=int, default=1, help="CPU training workers; each uses one thread.")
    args = p.parse_args()
    if args.jobs < 1:
        p.error("--jobs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("tune", "all"):
        tune(args.out, args.cache, args.jobs)
    if args.stage in ("train", "all"):
        train_final(args.out, args.cache, args.jobs)
    if args.stage in ("evaluate", "all"):
        evaluate(args.out, args.cache)


if __name__ == "__main__":
    main()