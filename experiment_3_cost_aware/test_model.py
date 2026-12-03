import unittest

import numpy as np
import pandas as pd
import torch

from market import CAPITAL, FEATURES, add_features, metrics, period, run_policy
from model import AWARE, DOUBLE, PLAIN, SCALE, Trader, fit, policy, q_values, rewards


def bars(opening, closing):
    n = len(opening)
    dates = pd.bdate_range("2019-12-30", periods=n)
    frame = pd.DataFrame({"Open": opening, "Close": closing}, index=dates)
    frame[FEATURES] = 0.0
    return period(frame, str(dates[0].date()), str(dates[-1].date()))


class ModelTests(unittest.TestCase):
    def test_actual_cash_and_shares_match_training_rewards(self):
        m = bars([100, 110, 119, 93, 100], [100, 112, 120, 95, 104])
        choices = np.array([[1, 1], [1, 1], [0, 0], [0, 0]])
        f = .001
        path = run_policy(m, choices, f)
        shares = CAPITAL / (110 * (1 + f))
        bought_fee, sold_fee = shares * 110 * f, shares * 93 * f
        after_sale = shares * 93 * (1 - f)
        np.testing.assert_allclose(path.equity, [shares*112, shares*120, after_sale, after_sale])
        np.testing.assert_allclose(path.fee_usd, [bought_fee, 0, sold_fee, 0])
        q_rewards = rewards(m, f)[np.arange(4), [0, 1, 1, 0], [1, 1, 0, 0]]
        np.testing.assert_allclose(q_rewards / SCALE, np.log1p(path.net_return))
        self.assertEqual(metrics(path)["trades"], 2)

    def test_initial_loss_is_in_drawdown(self):
        m = bars([100, 100, 50], [100, 50, 50])
        path = run_policy(m, np.ones((2, 2), dtype=int), 0)
        self.assertAlmostEqual(metrics(path)["max_drawdown"], -.5)

    def test_initial_return_of_split_uses_prior_signal(self):
        idx = pd.bdate_range("2019-01-01", periods=300)
        c = 100 * np.exp(.001 * np.arange(len(idx)) + .01 * np.sin(np.arange(len(idx))))
        raw = pd.DataFrame({"Open": c, "Close": c, "Volume": 1e6 + (np.arange(len(idx)) % 67)}, index=idx)
        day = idx[261]
        base = period(add_features(raw), str(day.date()), str(day.date()))
        edited = raw.copy()
        edited.loc[day:, ["Open", "Close"]] *= 1.8
        altered = period(add_features(edited), str(day.date()), str(day.date()))
        np.testing.assert_equal(base.days, [day])
        np.testing.assert_array_equal(base.x, altered.x)
        self.assertNotAlmostEqual(base.gap[0], altered.gap[0])

    def test_cost_aware_switch_threshold_and_tie(self):
        model = Trader(AWARE, .001)
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
            # The gain for being long falls inside the round-trip no-trade region.
            model.net.net[-1].bias.copy_(torch.tensor([0.0, .05, 4.0]))
            q = model(torch.zeros(1, len(FEATURES))).numpy()
        np.testing.assert_array_equal(policy(q), [[0, 1]])
        np.testing.assert_array_equal(policy(np.zeros((1, 2, 2))), [[0, 1]])
        self.assertAlmostEqual(q[0, 0, 1] - .05, -SCALE*np.log1p(.001), places=6)

    def test_seeded_training_and_state_dict_round_trip(self):
        m = bars([100, 110, 120, 130], [100, 112, 122, 133])
        for method in (PLAIN, DOUBLE, AWARE):
            def one():
                return next(fit(method, .001, m, .001, .95, (3,), 7))[1]
            net = one()
            twin = Trader(method, .001)
            twin.load_state_dict(net.state_dict())
            self.assertTrue(np.isfinite(q_values(net, m)).all())
            np.testing.assert_array_equal(q_values(net, m), q_values(twin, m))
            np.testing.assert_array_equal(q_values(net, m), q_values(one(), m))


if __name__ == "__main__":
    unittest.main()
