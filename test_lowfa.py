"""Run with python -m unittest test_lowfa. Only NumPy is needed."""

import unittest

import numpy as np

from lowfa_policy import DEFAULT_THRESHOLD, MAX_RELATIVE_PENALTY, relative_penalty, voice_scores


class LowFATests(unittest.TestCase):
    def test_speech_can_suppress_a_borderline_detection(self):
        self.assertEqual(DEFAULT_THRESHOLD, 0.72)
        quiet = relative_penalty(speech=0.1, cough=0.0, crest=9.0, flatness=0.05)
        speech = relative_penalty(speech=0.95, cough=0.0, crest=9.0, flatness=0.05)
        self.assertGreater(0.82 * (1 - quiet), DEFAULT_THRESHOLD)
        self.assertLess(0.82 * (1 - speech), DEFAULT_THRESHOLD)
        self.assertGreater(0.98 * (1 - speech), DEFAULT_THRESHOLD)

    def test_isolated_cough_frame_can_protect_mixed_audio(self):
        scores = np.zeros((2, 521))
        scores[0, 0] = 0.8
        scores[1, 2] = 1.0
        scores[0, 42] = 0.12
        scores[:, 43] = 1.0  # throat clearing is not the cough column
        speech, cough = voice_scores(scores)
        self.assertAlmostEqual(speech, 0.9)
        self.assertAlmostEqual(cough, 0.12)
        self.assertEqual(relative_penalty(speech=speech, cough=cough, crest=3, flatness=0.01), 0)

    def test_acoustic_penalty_requires_both_conditions(self):
        def penalty(crest, flatness):
            return relative_penalty(speech=0, cough=0, crest=crest, flatness=flatness)
        self.assertGreater(penalty(3, 0.01), 0)
        self.assertEqual(penalty(8, 0.01), 0)
        self.assertEqual(penalty(3, 0.05), 0)

    def test_bounds_and_monotonicity(self):
        self.assertEqual(MAX_RELATIVE_PENALTY, 0.15)
        for crest in (1.0, 4.0, 7.1, 10.0):
            for flatness in (0, 0.02, 0.09):
                grid = np.array([
                    [relative_penalty(speech=s, cough=c, crest=crest, flatness=flatness)
                     for s in (0, 0.4, 0.6, 0.85, 1)]
                    for c in (0, 0.01, 0.05, 0.1, 1)
                ])
                self.assertTrue(((0 <= grid) & (grid <= MAX_RELATIVE_PENALTY)).all())
                self.assertTrue((np.diff(grid, axis=1) >= 0).all())
                self.assertTrue((np.diff(grid, axis=0) <= 0).all())
                self.assertAlmostEqual(grid[0, -1], MAX_RELATIVE_PENALTY)

    def test_reject_invalid_scores(self):
        for scores in (np.zeros((2, 42)), np.empty((0, 521)), np.full((2, 521), np.nan),
                       np.full((2, 521), 1.1)):
            with self.assertRaises(ValueError):
                voice_scores(scores)
        with self.assertRaises(ValueError):
            relative_penalty(speech=0, cough=0, crest=float("nan"), flatness=0)


if __name__ == "__main__":
    unittest.main()
