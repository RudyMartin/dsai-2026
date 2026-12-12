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


def test_augmentation_is_off_when_predicting_and_on_when_training():
    m = tiny()
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 255, (1, 96, 96, 3)).astype(np.float32)   # not symmetric, so a flip changes it
    first = m.predict(x, verbose=0)
    assert np.allclose(first, m.predict(x, verbose=0), atol=1e-6)        # predicting is repeatable
    import keras
    scale = next(l for l in m.layers if isinstance(l, keras.layers.Rescaling))
    aug = keras.Model(m.input, scale.output)          # flip -> rotate -> zoom -> rescale
    expected = x / 127.5 - 1.0
    assert np.allclose(np.asarray(aug(x, training=False)), expected, atol=1e-5)   # off when predicting
    outs = [np.asarray(aug(x, training=True)) for _ in range(3)]
    assert any(not np.allclose(o, expected, atol=1e-3) for o in outs)             # on when training


def test_pixels_are_scaled_to_minus_one_one_and_compile_settings():
    import keras
    m = tiny()
    scale = next(l for l in m.layers if isinstance(l, keras.layers.Rescaling))
    out = np.asarray(scale(np.array([[0.0, 255.0]], np.float32)))
    assert np.allclose(out, [[-1.0, 1.0]])
    assert np.isclose(float(m.optimizer.learning_rate), 1e-4)
    assert getattr(m.loss, "name", m.loss) in ("sparse_categorical_crossentropy",)
