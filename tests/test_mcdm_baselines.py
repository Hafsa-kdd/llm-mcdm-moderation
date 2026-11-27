"""Nos TOPSIS / PROMETHEE II / ELECTRE doivent retrouver les scores de calculation_mcdm.xlsx.
On compare les SCORES (et non les rangs) : dans le cluster 7, deux alternatives sont
exactement à égalité et Excel les départage par des erreurs d'arrondi (~1e-17)."""
import numpy as np
import openpyxl
import pytest

from src.config import RAW
from src.mcdm_baselines import topsis_excel, promethee_excel, electre_excel, excel_ranks
from src.phase3_todim import load_cluster_inputs

PATH = RAW / "calculation_mcdm.xlsx"
INPUTS = load_cluster_inputs(PATH)
WB = openpyxl.load_workbook(PATH, data_only=True)
col = lambda ws, c, r0: np.array([ws[f"{c}{r}"].value for r in range(r0, r0 + 8)], float)


@pytest.mark.parametrize("k", range(8))
def test_topsis(k):
    X, w, _, _ = INPUTS[k]
    assert np.allclose(topsis_excel(X, w)[0], col(WB[f"Cluster {k}"], "X", 16), atol=1e-9)


@pytest.mark.parametrize("k", range(8))
def test_promethee(k):
    X, w, _, _ = INPUTS[k]
    assert np.allclose(promethee_excel(X, w)[0], col(WB[f"C{k} PROMETHEE II"], "AN", 16), atol=1e-9)


@pytest.mark.parametrize("k", range(8))
def test_electre(k):
    X, w, _, _ = INPUTS[k]
    assert np.allclose(electre_excel(X, w)[0], col(WB[f"C{k} ELECTRE II"], "AD", 4), atol=1e-9)


@pytest.mark.parametrize("k", range(7))          # cluster 7 : ex aequo départagés par Excel
def test_ranks_clusters_0_to_6(k):
    X, w, _, _ = INPUTS[k]
    E = excel_ranks(PATH)[k]
    assert topsis_excel(X, w)[1].tolist() == E["TOPSIS"]
    assert promethee_excel(X, w)[1].tolist() == E["PROMETHEE II"]
    assert electre_excel(X, w)[1].tolist() == E["ELECTRE (Excel)"]
