
import numpy as np
from bokbokbok.utils import clip_sigmoid

def test_clip_sigmoid():
    assert np.allclose(a=clip_sigmoid(np.array([100, 0, -100])),
                       b=[1 - 1e-15, 0.5, 1e-15])


def test_clip_sigmoid_float32_stays_inside_open_interval():
    p = clip_sigmoid(np.array([-40, 40], dtype=np.float32))
    assert np.all(p > 0) and np.all(p < 1)
    assert np.all(np.isfinite(np.log(p))) and np.all(np.isfinite(np.log(1 - p)))


def test_clip_sigmoid_accepts_scalars_and_does_not_mutate_input():
    assert np.isclose(clip_sigmoid(0.0), 0.5)
    z = np.array([1000.0, -1000.0])
    clip_sigmoid(z)
    assert np.array_equal(z, [1000.0, -1000.0])
