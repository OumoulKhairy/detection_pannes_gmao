"""Vérifie, avant un push, qu'aucune donnée Senelec n'est dans le commit.

Lancer depuis la racine du projet, après `git add .` :
    python scripts/verifier_avant_push.py

Contrôles sur les fichiers ajoutés à git (index) :
  1. aucun fichier dans data/, models/, reports/, mlruns/ (sauf les README.md et .gitkeep) ;
  2. aucun fichier de données (.xlsx, .csv, .parquet, .pkl, .joblib, .db, .pdf) ;
  3. aucun notebook avec des sorties (tableaux, graphiques, chiffres) ;
  4. aucun fichier de plus de 5 Mo.
Renvoie le code 1 s'il y a un problème : ne pas pousser dans ce cas.
"""
import json
import subprocess
import sys
from pathlib import PurePosixPath

DOSSIERS_INTERDITS = ("data/", "models/", "reports/", "mlruns/", "mlartifacts/")
EXTENSIONS_INTERDITES = {".xlsx", ".xls", ".csv", ".parquet", ".pkl", ".joblib", ".db", ".pdf"}
TAILLE_MAX = 5 * 1024 * 1024


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout


def main():
    fichiers = [f for f in git("ls-files", "--cached").decode("utf-8").splitlines() if f]
    problemes = []
    for f in fichiers:
        chemin = PurePosixPath(f)
        if f.startswith(DOSSIERS_INTERDITS) and chemin.name not in ("README.md", ".gitkeep"):
            problemes.append(f"{f} : dossier de données ou de résultats")
        if chemin.suffix.lower() in EXTENSIONS_INTERDITES:
            problemes.append(f"{f} : fichier de données ({chemin.suffix})")
        if f == "mlflow.db":
            problemes.append(f"{f} : base MLflow")
        contenu = git("show", f":{f}")                    # version qui partira sur GitHub
        if len(contenu) > TAILLE_MAX:
            problemes.append(f"{f} : {len(contenu) / 1e6:.1f} Mo (trop gros)")
        if chemin.suffix == ".ipynb":
            nb = json.loads(contenu)
            avec_sorties = sum(1 for c in nb.get("cells", []) if c.get("outputs"))
            if avec_sorties:
                problemes.append(f"{f} : {avec_sorties} cellule(s) avec des sorties (lancer : nbstripout --install, puis git add .)")

    print(f"{len(fichiers)} fichiers vérifiés.")
    if problemes:
        print("\nPROBLÈMES : NE PAS POUSSER\n" + "\n".join(f"  - {p}" for p in problemes))
        print("\nPour retirer un fichier de git sans le supprimer du PC : git rm --cached <fichier>")
        sys.exit(1)
    print("OK : aucune donnée Senelec dans le commit. Tu peux pousser.")


if __name__ == "__main__":
    main()
