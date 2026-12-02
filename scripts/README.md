# Scripts

| Script | Rôle |
|---|---|
| `verifier_avant_push.py` | Vérifie qu'aucune donnée Senelec (fichiers de données, notebooks avec sorties, dossiers `data/`, `models/`, `reports/`) n'est dans le commit. À lancer après `git add .` et avant `git push`. |

```bash
python scripts/verifier_avant_push.py
```
