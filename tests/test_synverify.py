import unittest
from fractions import Fraction

from synverify.core import DEM, avg_local_size, census, evaluate, ring_dem


def f(fr):
    return float(fr)


class TestDEM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dem = ring_dem()
        cls.p = Fraction(1, 100)

    def test_census_base(self):
        c = census(self.dem)
        self.assertEqual(c["n_mechanisms"], 16)
        self.assertEqual(c["syndromes_reached"], 256)
        self.assertEqual(c["undetectable_min_weight"], 4)
        self.assertEqual(c["stabilizer_min_weight"], 3)

    def test_posterior_sums_to_one(self):
        post = self.dem.posterior(self.p)
        self.assertEqual(sum(post.values()), Fraction(1))

    def test_posterior_matches_bruteforce(self):
        # DP hậu nghiệm đối chiếu liệt kê mọi tập lỗi ở DEM nhỏ hơn
        dem = ring_dem(m=6)
        p = Fraction(1, 20)
        post = dem.posterior(p)
        brute = {}
        ps = dem.probs(p)
        for mask in range(1 << dem.n):
            pr = Fraction(1)
            for i in range(dem.n):
                pr *= ps[i] if mask >> i & 1 else (1 - ps[i])
            key = (dem.syn[mask], dem.logi[mask])
            brute[key] = brute.get(key, Fraction(0)) + pr
        self.assertEqual(post, brute)

    def test_marginals_match_bruteforce(self):
        dem = ring_dem(m=6)
        p = Fraction(1, 20)
        s = 0b101101
        marg = dem.marginals(s, p)
        ps = [float(x) for x in dem.probs(p)]
        total = 0.0
        acc = [0.0] * dem.n
        for mask in range(1 << dem.n):
            if dem.syn[mask] != s:
                continue
            pr = 1.0
            for i in range(dem.n):
                pr *= ps[i] if mask >> i & 1 else (1 - ps[i])
            total += pr
            for i in range(dem.n):
                if mask >> i & 1:
                    acc[i] += pr
        for i in range(dem.n):
            self.assertAlmostEqual(marg[i], acc[i] / total, places=9)

    def test_zero_syndrome_proposes_empty(self):
        w = self.dem.weights(self.p)
        self.assertEqual(self.dem.propose_greedy(0, w), 0)
        self.assertEqual(self.dem.propose_marginal(0, self.p), 0)
        self.assertEqual(self.dem.propose_exact_local(0, w), 0)

    def test_commit_plus_defer_is_one(self):
        st = evaluate(self.dem, self.p, proposer="marginal")
        self.assertEqual(st["commit"] + st["defer"], Fraction(1))
        self.assertEqual(st["ler"], st["commit_err"] + st["defer_err"])

    def test_marginal_ler_equals_optimal(self):
        for p in (Fraction(1, 500), Fraction(1, 100), Fraction(1, 20)):
            st = evaluate(self.dem, p, proposer="marginal")
            self.assertEqual(st["ler"], st["ler_opt"])
            self.assertGreater(f(st["commit"]), 0.94)

    def test_exact_local_commits_all_but_mw_ler(self):
        st = evaluate(self.dem, Fraction(1, 20), proposer="exact_local", k=1)
        self.assertEqual(st["commit"], Fraction(1))
        self.assertEqual(st["ler"], st["ler_mw"])
        self.assertGreater(st["ler"], st["ler_opt"])

    def test_greedy_false_commits_dominate(self):
        st = evaluate(self.dem, self.p, proposer="greedy", k=1)
        self.assertGreater(f(st["ler"]), 10 * f(st["ler_opt"]))
        self.assertGreater(st["commit_err"], st["defer_err"])

    def test_greedy_k0_paradox(self):
        # K=0 hạn chế ứng viên nên greedy ít chốt sai hơn K=1
        st0 = evaluate(self.dem, self.p, proposer="greedy", k=0)
        st1 = evaluate(self.dem, self.p, proposer="greedy", k=1)
        self.assertLess(st0["ler"], st1["ler"])

    def test_tau_cliff_rescues_greedy(self):
        st = evaluate(self.dem, self.p, proposer="greedy", k=1, tau=8)
        self.assertEqual(st["ler"], st["ler_opt"])
        self.assertGreater(f(st["commit"]), 0.95)
        st_big = evaluate(self.dem, self.p, proposer="greedy", k=1, tau=100)
        self.assertGreater(st_big["ler"], st["ler"])

    def test_no_verify_worse_than_verify(self):
        a = evaluate(self.dem, self.p, proposer="greedy", verify=True)
        b = evaluate(self.dem, self.p, proposer="greedy", verify=False)
        self.assertLess(a["ler"], b["ler"])
        self.assertEqual(b["commit"], Fraction(1))

    def test_repair_raises_commit_and_ler(self):
        p = Fraction(1, 20)
        a = evaluate(self.dem, p, proposer="marginal")
        b = evaluate(self.dem, p, proposer="marginal", repair=True)
        self.assertGreater(b["commit"], a["commit"])
        self.assertGreater(b["ler"], a["ler"])

    def test_k_saturation_for_marginal(self):
        a = evaluate(self.dem, self.p, proposer="marginal", k=1)
        b = evaluate(self.dem, self.p, proposer="marginal", k=None)
        self.assertEqual(a["commit"], b["commit"])
        c = evaluate(self.dem, self.p, proposer="marginal", k=0)
        self.assertLess(c["commit"], a["commit"])

    def test_miscalibration_robust_then_breaks(self):
        p = Fraction(1, 20)
        base = evaluate(self.dem, p, proposer="marginal")
        mild = evaluate(self.dem, p, proposer="marginal",
                        assumed_p=Fraction(1, 500))
        self.assertEqual(base["commit"], mild["commit"])
        wild = evaluate(self.dem, p, proposer="marginal",
                        assumed_p=Fraction(1, 5))
        self.assertLess(wild["commit"], base["commit"])
        self.assertEqual(wild["ler"], wild["ler_opt"])

    def test_edges_only_near_zero_ler(self):
        # syndrome gần như xác định lớp logic: LER bằng tối ưu và ~3,4e-7
        dem = ring_dem(chords=False, hypers=False)
        st = evaluate(dem, self.p, proposer="marginal")
        self.assertEqual(st["ler"], st["ler_opt"])
        self.assertLess(f(st["ler"]), 1e-6)
        self.assertGreater(f(st["commit"]), 0.999999)

    def test_avg_local_size_grows_with_k(self):
        a = avg_local_size(self.dem, self.p, 0)
        b = avg_local_size(self.dem, self.p, 1)
        c = avg_local_size(self.dem, self.p, None)
        self.assertLess(a, b)
        self.assertEqual(c, Fraction(self.dem.n))

    def test_unreachable_syndrome_variant(self):
        # DEM không siêu cạnh có syndrome không tới được; evaluate không vỡ
        dem = ring_dem(hypers=False)
        st = evaluate(dem, self.p, proposer="exact_local")
        self.assertEqual(st["commit"] + st["defer"], Fraction(1))

    def test_backend_minweight_caps_ler(self):
        p = Fraction(1, 20)
        st = evaluate(self.dem, p, proposer="marginal", backend="minweight")
        self.assertEqual(st["ler"], st["ler_mw"])
        self.assertGreater(st["ler"], st["ler_opt"])


if __name__ == "__main__":
    unittest.main()
