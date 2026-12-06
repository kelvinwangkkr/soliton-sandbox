import datetime as dt
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "strategies" / "code"))

import tier_a1_lemma_killtest as tk


class TestTierA1LemmaKilltest(unittest.TestCase):
    def test_sec_acceptance_after_close_maps_to_next_session(self) -> None:
        dates = [
            dt.date(2026, 3, 9),   # Mon
            dt.date(2026, 3, 10),  # Tue
            dt.date(2026, 3, 11),  # Wed
        ]
        # 21:19 UTC is after US close (16:00 ET) -> must map to Tue 2026-03-10 (idx 1)
        idx_after = tk.align_sec_acceptance_to_session("2026-03-09", "2026-03-09T21:19:17.000Z", dates)
        self.assertEqual(idx_after, 1)

        # 13:30 UTC is pre-market -> tradable on Mon 2026-03-09 (idx 0)
        idx_pre = tk.align_sec_acceptance_to_session("2026-03-09", "2026-03-09T13:30:00.000Z", dates)
        self.assertEqual(idx_pre, 0)

        # Missing acceptance timestamp defaults conservatively to next trading day
        idx_missing = tk.align_sec_acceptance_to_session("2026-03-09", "", dates)
        self.assertEqual(idx_missing, 1)

    def test_clustered_t_stat_accounts_for_week_clustering(self) -> None:
        # 4 distinct clusters with positive net CAR
        obs = [
            tk.EventObs("P0318", "w", "2026-01-05", "2026-01-05", "2026-01-20", 1, 0.05, 0.002, 0.048, 10, "recent", "2026-W02"),
            tk.EventObs("P0318", "w", "2026-01-06", "2026-01-06", "2026-01-21", 1, 0.05, 0.002, 0.048, 10, "recent", "2026-W02"),
            tk.EventObs("P0318", "w", "2026-01-12", "2026-01-12", "2026-01-27", 1, 0.03, 0.002, 0.028, 10, "recent", "2026-W03"),
            tk.EventObs("P0318", "w", "2026-01-19", "2026-01-19", "2026-02-03", 1, 0.06, 0.002, 0.058, 10, "recent", "2026-W04"),
            tk.EventObs("P0318", "w", "2026-01-26", "2026-01-26", "2026-02-10", 1, 0.04, 0.002, 0.038, 10, "recent", "2026-W05"),
        ]
        t_val, n_c = tk.compute_clustered_t_stat(obs)
        self.assertEqual(n_c, 4)
        self.assertGreater(t_val, 5.0)

    def test_kill_verdict_logic(self) -> None:
        neg_obs = [
            tk.EventObs("X", "w", f"2026-01-0{i}", f"2026-01-0{i}", f"2026-01-1{i}", 1, -0.02, 0.002, -0.022, 10, "recent", f"2026-W0{i}")
            for i in range(1, 6)
        ]
        s = tk.summarize_obs("X", "Neg test", "w", "Tier_A1_Oracle", neg_obs)
        self.assertEqual(s.verdict, "KILL_CANDIDATE")


if __name__ == "__main__":
    unittest.main()
