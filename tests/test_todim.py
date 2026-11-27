"""Tests : notre TODIM doit retrouver les valeurs de calculation_mcdm.xlsx
et les Tableaux 5 et 6 de l'article.  Lancer : pytest -q"""
import numpy as np
import pytest

from src.config import RAW
from src.phase3_todim import todim, load_cluster_inputs

TABLE5 = np.array([  # xi publiés (lignes = décisions, colonnes = clusters 0..7)
    [1.0000, 0.7900, 1.0000, 1.0000, 1.0000, 1.0000, 0.9094, 1.0000],
    [0.8772, 0.9020, 0, 0, 0, 0, 0, 0],
    [0.6240, 0.4416, 0.8844, 0.7514, 0.9465, 0.9324, 0.7969, 0.7012],
    [0.3970, 0.4416, 0.7493, 0.8839, 0.8888, 0.8132, 0.6693, 0.6747],
    [0, 1, 0, 0, 0.4309, 0.5575, 0.2288, 0.2616],
    [0] * 8, [0] * 8,
    [0, 0, 0, 0, 0.3680, 0, 1, 0.2616]])
TABLE6 = np.array([
    [1, 3, 1, 1, 1, 1, 2, 1], [2, 2, 4, 4, 6, 5, 6, 6], [3, 4, 2, 3, 2, 2, 3, 2],
    [4, 4, 3, 2, 3, 3, 4, 3], [5, 1, 4, 4, 4, 4, 5, 4], [5, 6, 4, 4, 6, 5, 6, 6],
    [5, 6, 4, 4, 6, 5, 6, 6], [5, 6, 4, 4, 5, 5, 1, 4]])

INPUTS = load_cluster_inputs(RAW / "calculation_mcdm.xlsx")


@pytest.mark.parametrize("c", range(8))
def test_matches_excel(c):
    X, w, theta, xi_excel = INPUTS[c]
    assert np.allclose(todim(X, w, theta)[1], xi_excel, atol=1e-9)


@pytest.mark.parametrize("c", range(8))
def test_matches_table5_and_table6(c):
    X, w, theta, _ = INPUTS[c]
    _, xi, rank = todim(X, w, theta)
    assert np.allclose(np.round(xi, 4), TABLE5[:, c], atol=1e-4)
    assert rank.tolist() == TABLE6[:, c].tolist()


def test_theta_is_one():
    assert all(v[2] == 1 for v in INPUTS.values())
