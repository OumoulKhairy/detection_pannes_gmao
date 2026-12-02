# Données (non versionnées)

Les données appartiennent à la **Senelec** et ne sont **jamais** poussées sur GitHub.

Pour exécuter le projet, placer l'export GMAO ici :
```
data/
├── raw/
│   └── FaitOT.xlsx          ← export GMAO brut (un OT par ligne), fourni par la Senelec
└── processed/               ← créé par les notebooks 01_04 et 01_05
    ├── dataset.parquet
    ├── train.parquet
    ├── val.parquet
    └── test.parquet
```

Colonnes utilisées de `FaitOT.xlsx` : `codeOT`, `codeEquipement`, `typeIntervention`, `dateDebutPrevue` (date de réalisation), `dateCreation` (date de saisie), `familleEquipement`, `fonction`, `zone`, `coutMaintenance`, `Equipement_Parent`. La liste complète et les types sont dans `settings/params.py`.
