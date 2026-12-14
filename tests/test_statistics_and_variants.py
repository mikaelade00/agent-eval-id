import unittest

from evals.generate_variants import meaning_problems
from evals.statistics import cluster_bootstrap_interval, summarize, wilson_interval


class WilsonTests(unittest.TestCase):
    def test_three_of_three_is_not_proof_of_100_percent(self) -> None:
        low, high = wilson_interval(3, 3)
        self.assertEqual(high, 1.0)
        self.assertLess(low, 0.5)  # with 3 runs, the real rate can still be below 50%

    def test_more_runs_give_a_narrower_range(self) -> None:
        low_few, high_few = wilson_interval(9, 10)
        low_many, high_many = wilson_interval(90, 100)
        self.assertLess(high_many - low_many, high_few - low_few)

    def test_the_range_stays_between_0_and_1(self) -> None:
        for passes in (0, 1, 5):
            low, high = wilson_interval(passes, 5)
            self.assertGreaterEqual(low, 0.0)
            self.assertLessEqual(high, 1.0)


class ClusterBootstrapTests(unittest.TestCase):
    def test_failures_in_one_case_widen_the_range(self) -> None:
        # 310/320 either way; only how the failures are spread over the cases differs.
        spread = [(9, 10)] * 10 + [(10, 10)] * 22
        clustered = [(0, 10)] + [(10, 10)] * 31
        low_spread, _ = cluster_bootstrap_interval(spread)
        low_clustered, _ = cluster_bootstrap_interval(clustered)
        self.assertLess(low_clustered, low_spread)
        self.assertLess(low_clustered, wilson_interval(310, 320)[0])  # Wilson is too sure here

    def test_same_input_gives_the_same_range(self) -> None:
        per_case = [(2, 3), (3, 3), (1, 3)]
        self.assertEqual(cluster_bootstrap_interval(per_case), cluster_bootstrap_interval(per_case))

    def test_one_case_group_keeps_the_wilson_range(self) -> None:
        summary = summarize([{"case_id": "a", "category": "x", "passed": True, "checks": []}] * 3)
        self.assertEqual(summary["categories"]["x"]["bootstrap"], [1.0, 1.0])
        self.assertLess(summary["categories"]["x"]["low"], 0.5)  # Wilson wins: 3/3 is not proof


class SummaryTests(unittest.TestCase):
    def test_flaky_and_always_failing(self) -> None:
        def result(case_id: str, passed: bool) -> dict:
            checks = [] if passed else [{"check": "created", "passed": False}]
            return {"case_id": case_id, "category": "create", "passed": passed, "checks": checks}

        summary = summarize(
            [result("a", True), result("a", False), result("b", False), result("b", False), result("c", True)]
        )
        self.assertEqual(summary["flaky"], ["a"])
        self.assertEqual(summary["always_failing"], ["b"])
        self.assertEqual(summary["overall"]["passes"], 2)
        self.assertEqual(summary["cases"]["b"]["failed_checks"], {"created": 2})


class VariantGateTests(unittest.TestCase):
    def test_same_meaning_passes(self) -> None:
        self.assertEqual(meaning_problems("catat makan siang 50rb pake gopay", "tlg catet mkn siang 50 ribu pk GoPay ya"), [])
        self.assertEqual(meaning_problems("bayar 32.500 cash", "bayar tunai 32500"), [])

    def test_changed_amount_is_dropped(self) -> None:
        problems = meaning_problems("catat makan 50rb pake gopay", "catat makan 15rb pake gopay")
        self.assertTrue(any("amounts" in p for p in problems))

    def test_changed_or_added_wallet_is_dropped(self) -> None:
        self.assertTrue(meaning_problems("catat makan 30rb", "catat makan 30rb pake bca"))
        self.assertTrue(meaning_problems("bayar 50rb pake gopay", "bayar 50rb pake bca"))

    def test_lost_time_word_is_dropped(self) -> None:
        self.assertTrue(meaning_problems("kemarin beli bensin 100rb cash", "beli bensin 100rb cash"))

    def test_short_forms_of_time_words_keep_the_meaning(self) -> None:
        self.assertEqual(meaning_problems("transaksi tanggal 10 harusnya 35rb", "transaksi tgl 10 harusnya 35rb"), [])
        self.assertEqual(meaning_problems("kopi kemarin pakai gopay", "kopi kemaren pake gopay"), [])
        self.assertEqual(meaning_problems("total bulan ini?", "total this month?"), [])
        self.assertEqual(meaning_problems("tanggal 1 desember", "tgl 1 Des"), [])

    def test_seratus_ribu_goes_to_the_human(self) -> None:
        self.assertEqual(meaning_problems("bensin 100rb cash", "bensin seratus ribu tunai"), [])

    def test_spelled_amount_goes_to_the_human(self) -> None:
        self.assertEqual(meaning_problems("makan 50rb pake gopay", "makan lima puluh ribu pake gopay"), [])


if __name__ == "__main__":
    unittest.main()
