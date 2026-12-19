import unittest

import experiment as e


class Tests(unittest.TestCase):
    def test_shape(self):
        x = e.torch.rand(2, 1, 32, 32)
        for net in e.models().values():
            self.assertEqual(e.predict(net, e.degrade(x)).shape, x.shape)

    def test_metric(self):
        a = e.np.zeros((16, 16))
        self.assertLess(e.metrics(a, a + 0.5)["SSIM"], 0.1)
