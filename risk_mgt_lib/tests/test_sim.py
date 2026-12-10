import numpy as np

from riskill import sim

def test_chol_psd():
    data = np.array([[1., 0.9, 0.9],
                     [0.9, 1., 0.9],
                     [0.9, 0.9, 1.]])
    root = sim.Direct.chol_psd(data)
    assert np.isclose(root@root.T, data).all()

def test_conduct_pca():
    data = np.array([[1., 0.9, 0.9],
                     [0.9, 1., 0.9],
                     [0.9, 0.9, 1.]])
    expected_values = np.array([2.8, 0.1, 0.1])
    expected_explained = [2.8/3, 2.9/3, 1.]
    values, vectors, explained = sim.PCA.conduct_pca(data)
    np.testing.assert_allclose(values, expected_values)
    np.testing.assert_allclose(explained, expected_explained)
    # Signs and bases within repeated eigenspaces are not unique.
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(data @ vectors, vectors * values, atol=1e-12)
    np.testing.assert_allclose(vectors @ np.diag(values) @ vectors.T, data)
