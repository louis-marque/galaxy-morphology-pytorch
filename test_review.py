import unittest
import numpy as np
from review import review


class ReviewTests(unittest.TestCase):
    def test_archive(self):
        with np.load('artifacts/results.npz') as d:
            s = review(d['views'],d['labels'])
            self.assertEqual(list(s.values())[:4],[225,[173,177,179],11,5])
            self.assertEqual(list(s.values())[5:],[46,62,24,28,52,23])

    def test_unanimous_error(self):
        s = review(np.eye(10)[np.zeros((2,8),int)], [0,1])
        self.assertEqual((s['errors'],s['budget'],s['paired_p']), (1,0,1.))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            review(np.zeros((1,8,10)),[2])
