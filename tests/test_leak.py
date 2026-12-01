import numpy as np

from ballmodel import augment, config, leaktest
from tests.conftest import ball_image


def _crop(seed=1):
    from ballmodel import ballcrop
    from PIL import Image
    import io
    buf = io.BytesIO(); ball_image(seed).save(buf, "JPEG", quality=95)
    img = ballcrop.decode_upload(buf.getvalue())
    return ballcrop.crop_ball(img, ballcrop.locate_ball(img), config.STORE_SIZE)


def test_swap_keeps_ball_changes_background():
    crop = _crop()
    rng = np.random.default_rng(0)
    pool = [np.full_like(crop, 200)]
    for _ in range(6):
        out = augment.swap_background(crop, rng, pool)
        assert np.array_equal(out[256, 256], crop[256, 256])           # ball centre untouched
    outs = [augment.swap_background(crop, np.random.default_rng(i), pool)[5, 5] for i in range(10)]
    assert len({tuple(o) for o in outs}) > 3                             # corner changes


def _fake(n_sets, n_groups, leak, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.uniform(0, 60, n_sets)
    X = rng.normal(0, 1, (n_sets, 5))
    if leak:
        X[:, 0] += y / 10                                                # background follows life
    return X, y, np.arange(n_sets) % n_groups


def test_leak_detected_when_background_tracks_life():
    X, y, g = _fake(40, 8, leak=True)
    s = leaktest.score(X, y, g, n_perm=100)
    assert s["mae"] < s["baseline_mae"] and s["p"] < 0.05


def test_no_leak_on_random_background():
    X, y, g = _fake(40, 8, leak=False)
    s = leaktest.score(X, y, g, n_perm=100)
    assert s["p"] > 0.05


def test_features_ring_ignores_ball():
    crop = _crop()
    inner, ring = leaktest._regions(config.STORE_SIZE)
    other = crop.copy(); other[inner] = 255                               # change only the ball
    assert np.allclose(leaktest.features(crop, ring), leaktest.features(other, ring))


def test_constant_train_feature_does_not_blow_up():
    X, y, g = _fake(12, 12, leak=False)
    X[:, 1] = 0; X[0, 1] = 5                                             # nonzero only in one test row
    s = leaktest.score(X, y, g, n_perm=20)
    assert s["mae"] < 3 * s["baseline_mae"]
