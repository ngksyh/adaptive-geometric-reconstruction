import unittest

import numpy as np

from run_b3a import BASE, GAP, POLICIES, alias, cases, diagnostics, region, sample, seed_for


class B3a(unittest.TestCase):
    def test_cases_seeds_alias(self):
        saved = list(cases())
        self.assertEqual(len(saved), 52)
        self.assertEqual([case[0] for case in saved[-4:]], ["boundary_peak", "alias", "bumps", "doppler"])
        self.assertEqual(seed_for(48, "S1", 19), BASE+4819)
        self.assertEqual(seed_for(48, "S2", 19), seed_for(48, "R2", 19))
        self.assertIsNone(seed_for(48, "R1", 0))
        np.testing.assert_array_equal(alias(np.arange(17)/16), np.zeros(17))
        self.assertAlmostEqual(float(alias(1/32)), 1)
        self.assertEqual([region(x) for x in (0,.125,.5,.99999,1)], [0,1,4,7,7])

    def test_budget_all_policies(self):
        for code in POLICIES:
            with self.subTest(code=code):
                queried = []
                def probe(x):
                    queried.append(x)
                    return x, float(alias(x))
                initial, rounds, _, _ = sample(probe,code,seed_for(49,code,0))
                regional, min_gap, points = diagnostics(initial,rounds,code,enrich=True)
                self.assertEqual(len(points), len(set(queried)))
                self.assertEqual(len(queried), 129)
                self.assertGreaterEqual(min_gap,GAP)
                events = [e for group in rounds for e in group["events"]]
                self.assertEqual([e[1] for e in events],queried[9:])
                self.assertEqual([e[3] for e in events],
                                 [code not in ("A","B","R0") and j%5==0 for j in range(1,121)])
                self.assertEqual(sum(z["observations"] for z in regional[-1]),129)
                for event in events:
                    self.assertEqual(event[10],(event[8]-event[7])*event[5]/2)
                global_checks = sum(z["global_checks"] for stage in regional for z in stage)
                self.assertEqual(global_checks,24 if code=="S1" else 0)
                if code == "A":
                    self.assertTrue(all(y==0 for _,y in points if _ in queried[:17]))

    def test_draw_formulas(self):
        for code in ("R2", "S1", "S2"):
            seed = 713
            init, rounds, _, _ = sample(lambda x:(x,x*x), code,seed)
            diagnostics(init,rounds,code,enrich=True)
            points = [x for x,_ in init]
            rng = np.random.default_rng(seed)
            for group in rounds:
                for i,x,_,ex,*tail in group["events"]:
                    widths = np.diff(points)
                    if ex and code == "S1":
                        self.assertEqual(x,float(rng.random()))
                    if ex and code == "S2":
                        dist = .5*(widths/widths.sum()+widths**2/(widths**2).sum())
                        self.assertEqual(i,int(rng.choice(len(widths),p=dist)))
                        self.assertEqual(x,float(points[i]+widths[i]*rng.random()))
                    if ex and code == "R2":
                        self.assertEqual(x,float(points[i]+widths[i]*rng.uniform(.25,.75)))
                    points.insert(i+1,x)

    def test_region_drift_starts_after_global_audit(self):
        initial = [(i/8,0.) for i in range(9)]
        rounds = [{"events": [[0,.0625,1.,True,1.,1.,False],
                             [0,.03125,1.,False,1.,.5,False]]}]
        states, _, _ = diagnostics(initial,rounds,"S1",enrich=True)
        first,last = states[0][0],states[1][0]
        self.assertIsNone(first["g_since_global"])
        self.assertEqual(last["added"],2)
        self.assertEqual(last["global_checks"],1)
        self.assertEqual(last["global_age"],1)
        self.assertEqual(last["age"],0)
        self.assertEqual(last["g_since_global"],.0625*.5/2)
        self.assertEqual(last["g_sum"],.125/2+.0625*.5/2)
        self.assertIsNone(states[1][1]["mean_residual"])
        self.assertAlmostEqual(sum(z["max_gap"] for z in states[0]),1)

    def test_underspaced_archive_rejected(self):
        x = float(np.nextafter(.5,1.))
        rounds = [{"events": [[4,x,0.,False,1.,0.,False]]}]
        with self.assertRaisesRegex(ValueError,"spacing"):
            diagnostics([(i/8,0.) for i in range(9)],rounds,"R0")


if __name__ == "__main__":
    unittest.main()
