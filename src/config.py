"""Chemins, nom du modèle LLM, paramètres (k, theta, seed).

Tout est lu depuis config.yaml : pour changer de modèle ou de paramètre,
on modifie config.yaml, pas le code.
"""
from pathlib import Path
import yaml

# Racine du projet = dossier parent de src/
ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "config.yaml", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

RAW = ROOT / CFG["paths"]["raw"]
PROCESSED = ROOT / CFG["paths"]["processed"]
CACHE = ROOT / CFG["paths"]["cache"]
FIGURES = ROOT / CFG["paths"]["figures"]
TABLES = ROOT / CFG["paths"]["tables"]
PROMPTS = ROOT / "prompts"

for d in (PROCESSED, CACHE, FIGURES, TABLES):
    d.mkdir(parents=True, exist_ok=True)


def load_prompt(name: str) -> str:
    """Lit un prompt du dossier prompts/ (ex: 'box1_extract_types')."""
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8").strip()
