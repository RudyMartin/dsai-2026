import numpy as np

from campkit.model import build_model


def tiny():
    return build_model(weights=None, size=96, alpha=0.35)


def test_outputs_one_probability_per_class():
    m = tiny()
    p = m.predict(np.full((2, 96, 96, 3), 128.0, np.float32), verbose=0)
    assert p.shape == (2, 5)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)


def test_pretrained_base_is_frozen():
    m = tiny()
    base = next(l for l in m.layers if l.name.startswith("mobilenetv2"))
    assert base.trainable is False
    assert len(m.trainable_weights) == 4        # Dense(128) + Dense(5): kernels and biases


def test_saved_model_reloads_and_predicts_the_same(tmp_path):
    import keras
    m = tiny()
    x = np.random.default_rng(0).uniform(0, 255, (1, 96, 96, 3)).astype(np.float32)
    path = tmp_path / "m.keras"
    m.save(path)
    again = keras.models.load_model(path)
    assert np.allclose(m.predict(x, verbose=0), again.predict(x, verbose=0), atol=1e-5)
