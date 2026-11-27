"""Où enregistrer les résultats sans créer de doublons sur le Drive partagé.

Quand un membre réécrit un fichier créé par un autre, le Drive monté dans Colab
crée parfois une copie au lieu de l'écraser. Pour l'éviter, chaque membre écrit
dans son propre sous-dossier : outputs/<RUN_BY>/tables, /figures, /models.
"""
from src.config import ROOT


def out_dir(run_by: str, kind: str):
    """Dossier de sortie personnel, ex. out_dir('marwa', 'tables')."""
    d = ROOT / "outputs" / run_by / kind
    d.mkdir(parents=True, exist_ok=True)
    return d
