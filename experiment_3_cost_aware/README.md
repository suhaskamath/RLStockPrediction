# A fee-aware DQN for SPY

The progress report identified two problems with the original trader. It traded about 205 times in five years, and its returns varied widely between seeds. This experiment trains a trader on the same eight price and volume features, makes its switching fee explicit, and compares it with two neural-network controls under identical market conditions.

On the previously studied 2020–2024 SPY dates, the new fee-aware model averaged **52.8 trades** and **84.0% cumulative return** across 20 individual seeds. The progress report recorded 205.4 trades and 40.5% return across five seeds. Execution timing, training and the portfolio inputs also changed. The matched controls below isolate the contribution of the fee-aware architecture. On the additional 2025 holdout, all three primary ensembles made exactly the same five trades.

## SPY results at a 0.10% one-way fee

The primary ensemble averages the Q-values of ten networks before taking an action. The repeat ensemble uses ten different seeds. Each test period starts in cash with $10,000. Returns are total returns after fees. The random row averages 20 individual policies.

| Strategy | 2020–24 return | Sharpe | Trades | 2025 return | Sharpe | Trades |
|---|---:|---:|---:|---:|---:|---:|
| Fee-aware Double DQN, primary | 122.1% | 0.92 | 33 | 12.4% | 0.72 | 5 |
| Fee-aware Double DQN, repeat | 84.6% | 0.74 | 47 | 8.2% | 0.52 | 7 |
| Ordinary Double DQN, primary | 125.6% | 0.92 | 27 | 12.4% | 0.72 | 5 |
| Vanilla DQN, primary | 129.2% | 0.94 | 37 | 12.4% | 0.72 | 5 |
| Buy and hold | 95.2% | 0.74 | 1 | 16.9% | 0.90 | 1 |
| Moving average 5/20 | 71.2% | 0.91 | 64 | 12.2% | 1.20 | 13 |
| Random | −4.6% | −0.01 | 420.1 | 1.0% | 0.08 | 83.7 |

The first fee-aware ensemble spent 95.4% of sessions long in 2020–2024 and 95.6% in 2025. In 2025 it experienced the same 18.8% maximum drawdown as buy-and-hold. The moving-average rule earned 12.2% with a 5.3% maximum drawdown. The month-by-month position chart helps explain how much the agent relied on holding SPY.

![SPY portfolio values, cumulative returns and time invested](results/spy_performance.png)

Across the 20 individual fee-aware networks, the standard deviation of 2020–2024 return was 14.6 percentage points. The original report recorded 38.4 points. In the matched experiment, ordinary Double DQN averaged 53.1 trades per seed and the fee-aware version averaged 52.8. The small difference gives little reason to attribute the lower trade count to the fee term alone.

For 2020–2024, the primary fee-aware ensemble's Sharpe difference versus buy-and-hold was +0.18, with a paired 95% interval of −0.12 to +0.44. Against ordinary Double DQN the difference was +0.005, with an interval of −0.16 to +0.17. On the additional 2025 holdout the difference versus buy-and-hold was −0.19, with an interval of −0.80 to +0.12. These intervals resample matching dates in circular 21-session blocks, using 4,000 draws. They describe variation within each observed market path. The independent seed panel measures a different source of variation.

## What the model learns

At each close, the agent knows its current position and uses the project's 1-, 5-, 10- and 20-day returns, 5/20 moving-average ratio, distance from the 20-day moving average, volume z-score and 20-day volatility. Both economically distinct target positions, cash and fully invested, are available. Repeating the position means hold. Moving into stock means buy. Moving out means sell. All decisions fill at the next open.

Each training date supplies the simulated outcomes of staying in cash, buying, holding stock and selling. This is possible under the project's assumption that its own order does not change historical prices. All three models receive the same four transitions and learn only from training dates. Full action coverage removes the need to tune an exploration schedule in this experiment.

For the fee-aware model, the network estimates the value of cash, the value of holding stock and a common adjustment for stock already held overnight. A switch at the next open has a known cost. With fee rate `c`, a purchase multiplies wealth by `1 / (1 + c)` and a sale by `1 − c`. These exact terms enter the model's action scores. This gives a concrete holding rule. If the expected benefit of moving into stock is too small to cover the entry fee, the agent stays in cash. A small reversal can likewise leave it invested. Actual portfolio accounting deducts each executed fee once.

The two controls learn action values directly from market features and the current position. Vanilla DQN takes the maximum over the target network's next-action values. Double DQN uses the online network to select that action and the target network to value it. All three use the same two 32-unit hidden layers, training dates, net log-return targets, update count, batch size and fee. The common network building block comes from Experiment 2.

## What was frozen

| Stage | Data and decision |
|---|---|
| Train | SPY observations from 2005 through 2017, with a 60-session feature warm-up. The final training transition ends on December 29, 2017. |
| Validate | SPY from January 2018 through December 2019. Compare three learning-rate and discount combinations at 300 and 900 updates. For each setting, take the median Sharpe over seeds 100–102 within each method, then average the three methods equally. |
| Freeze | Learning rate 0.001, discount 0.95, 900 updates, batch 128, target copy every 100 updates. The same setting applies to all three models and all fees. |
| Evaluate | SPY from 2020 through 2024 is a previously reported period. Calendar 2025 is the additional holdout, beyond both existing experiments. Seeds 0–9 and 10–19 form separate ensembles. The four other stocks receive the frozen SPY weights directly. |

The simulator uses adjusted daily OHLC prices, zero interest on cash and a zero risk-free rate in the Sharpe calculation, consistent with the progress report's cash assumption. It credits the overnight price change to the existing holding, executes at the next open, then credits the intraday return to the new holding. Fees are proportional to actual traded notional. The portfolio is marked at the final close. The first tradable day in each period uses the previous session's signal. Volatility and Sharpe use 252 sessions per year. A constant return series receives a Sharpe score of zero.

The repository's later walk-forward study already tested ten-seed ensembles, several market feature groups, next-open execution and rolling evaluation windows. Its strongest macro result weakened on replication. The present experiment returns to the report's all-in/all-out actions and 0.10% primary fee to answer the narrower turnover question. Its absolute scores use a different protocol from both previous studies.

## Fees and transfer to other stocks

Each SPY fee condition received its own training run with the frozen settings. This tests how the learned policy responds when costs change during training. The returns compare different policies.

| Fee per side | SPY 2020–24 return | Trades | SPY 2025 return | Trades |
|---|---:|---:|---:|---:|
| 0.00% | 77.9% | 219 | 21.1% | 40 |
| 0.10% | 122.1% | 33 | 12.4% | 5 |
| 0.50% | 91.4% | 3 | 12.0% | 3 |

The four stocks were named in the proposal. The table uses the primary fee-aware SPY ensemble and a 0.10% fee. No stock-specific fitting or selection was performed.

| Stock | Agent 2020–24 | Hold 2020–24 | Agent 2025 | Hold 2025 |
|---|---:|---:|---:|---:|
| AAPL | 312.1% | 248.4% | 13.6% | 9.6% |
| MSFT | 182.8% | 177.3% | 3.2% | 14.4% |
| AMZN | 151.4% | 133.8% | −1.4% | 3.9% |
| TSLA | −3.1% | 1,325.6% | 66.8% | 15.2% |

The change in the TSLA result between periods illustrates the limits of transfer from a broad index to a volatile stock. For the project report, the evidence supports lower turnover under the revised training setup and leaves a reliable performance advantage over buy-and-hold open.

## Run it

The download is an addition to [RLStockPrediction at revision e478004](https://github.com/suhaskamath/RLStockPrediction/tree/e4780047aa008dbc6acff1bb687a8633fb548083). Extract it in the repository root, next to `experiment_1_baseline` and `experiment_2_walkforward`. The new experiment imports the existing feature builder and network class. If you also want the changes to the older walk-forward trainer, apply the included `project-update.patch` from the repository root.

```bash
git apply --check project-update.patch
git apply project-update.patch
```

From the repository root, create a Python environment if needed. The experiment was verified with Python 3.12 and CPU PyTorch 2.11.

```bash
cd experiment_3_cost_aware
python -m pip install -r requirements.txt
python -m unittest -v test_model
python run.py all --jobs 4
```

The last command recreates the sweep, freezes its setting, trains the final weights and writes fresh outputs to `work/`. To evaluate the supplied checkpoints directly, run `python run.py evaluate --out results`. To regenerate the figure and summary tables from the supplied daily returns offline, run `python summarize.py results`. Separate `tune`, `train` and `evaluate` stages are available. Daily Yahoo Finance quotes are cached locally. Because adjusted history can be revised, each run records SHA-256 fingerprints for its data and checkpoints. The supplied results and weights were reproduced in a second full run against the same cache.

The walk-forward trainer patch also enables the options the report calls for. In the original source, the configuration log could record `double=false`, a different batch size or a different target interval while the agent used its defaults. To run a vanilla DQN from `experiment_2_walkforward/` with the patched trainer, use `python src/run_train.py --variants price --folds 0-0 --seeds 1 --jobs 1 --tag vanilla_ --set double=false batch=64 target_every=500`. A distinct tag identifies each configuration. The older trainer uses the dependencies in its own `requirements.txt`.

## Files for the report

| File under `results/` | Contents |
|---|---|
| `frozen.json` and `validation_trials.csv` | Selection rule, dates, software versions, candidate scores and final settings |
| `models/` and `model_manifest.json` | 100 PyTorch checkpoints with their configuration and checksums |
| `metrics.csv` and `seed_summary.csv` | All 1,056 strategy, seed and period records, plus across-seed means and standard deviations |
| `ensemble_and_benchmarks.csv` | Ensemble panels and deterministic baselines for all five assets |
| `paired_sharpe.csv` | Paired date-block confidence intervals versus ordinary Double DQN, buy-and-hold and moving average |
| `daily.csv.gz` | Daily closing equity, net returns, post-trade position, buy/sell/hold, fees and turnover for the ensembles and deterministic benchmarks |
| `spy_performance.png` | Portfolio value, cumulative return and monthly time invested on SPY |

The evaluation is a historical simulation with one additional holdout year. The four stock tests use the same calendar period. Trading assumes fills at the adjusted open and the stated proportional fee. Realized spreads, market impact and taxes are outside the simulator.
