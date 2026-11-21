### S2 : qualité et décision par colonne

| colonne | type | manquants_% | modalités_ou_valeurs_distinctes | min | médiane | p99 | max | décision | raison | part_de_la_première_% |
|---|---|---|---|---|---|---|---|---|---|---|
| codeOT | int64 | 0.0 | 175291 | 2017000007.0 | 2024091147.0 | 2026260256.5 | 2026284471.0 | garder | identifiant ; 756 doublons (ligne avec l'unité gardée, l'autre « DD » supprimée) |  |
| codeEquipement | string | 0.0 | 46564 |  |  |  |  | convertir en texte | 5 codes lus comme nombres par Excel ; clé de l'équipement | 1.3 |
| etatOT | category | 0.0 | 30 |  |  |  |  | écarter | état administratif (décision de l'encadrant) | 59.9 |
| intervention | string | 0.0 | 24641 |  |  |  |  | écarter | répète typeIntervention en plus fin (106+ modalités) | 6.1 |
| typeIntervention | category | 0.0 | 15 |  |  |  |  | garder | CORR = panne ; PREV et les 13 autres types servent de variables d'historique | 64.1 |
| classeIntervention | category | 7.3 | 106 |  |  |  |  | garder (dernière panne) | 7,3 % manquants ; sert à la nature de la dernière panne, modalités rares regroupées | 38.2 |
| zone | category | 0.0 | 38 |  |  |  |  | garder (catégorie) | converti en texte (la zone « 1000 » était un nombre) ; modalités rares regroupées | 54.6 |
| fonction | category | 0.0 | 154 |  |  |  |  | garder (catégorie) | 154 modalités : regroupement des rares + taux de panne passé | 10.6 |
| familleEquipement | category | 0.3 | 268 |  |  |  |  | garder (catégorie) | 268 modalités : regroupement des rares + taux de panne passé ; sert au périmètre | 21.5 |
| entiteIntervention | category | 0.5 | 70 |  |  |  |  | garder pour le doublon | sert à départager les doublons de codeOT | 68.0 |
| entiteAction | category | 0.0 | 54 |  |  |  |  | écarter | répète fonction et zone | 16.2 |
| dateCreation | datetime64[us] | 0.0 | 135928 |  |  |  |  | garder (date) | date de saisie : un OT n'est visible qu'à partir de cette date |  |
| dateDebutPrevue | datetime64[us] | 0.0 | 5165 |  |  |  |  | garder (date) | date de réalisation = date de la panne |  |
| dateFinPrevue | datetime64[us] | 0.0 | 6187 |  |  |  |  | écarter | décrit l'intervention (durée) |  |
| numeroPlan | float64 | 78.3 | 428 | 1.0 | 417.0 | 926.0 | 954.0 | écarter | vide à 78 %, préventifs seulement |  |
| coutMaintenance | float64 | 0.0 | 73675 | 0.0 | 23888.3 | 5890246.4 | 398918789.6 | garder (écrêté à 0, log) | valeurs négatives mises à 0 ; très asymétrique : log1p |  |
| CoutMainDoeuvre | float64 | 0.0 | 23052 | 0.0 | 4224.4 | 286930.1 | 99835500.0 | écarter | détail de coutMaintenance |  |
| CoutMateriel | float64 | 0.0 | 27357 | 0.0 | 0.0 | 4947845.5 | 330312000.0 | écarter | détail de coutMaintenance |  |
| CoutService | float64 | 0.0 | 5827 | 0.0 | 0.0 | 1702400.0 | 141669000.0 | écarter | détail de coutMaintenance |  |
| CoutMoyen | float64 | 0.0 | 1670 | 0.0 | 0.0 | 239925.0 | 2236006.6 | écarter | détail de coutMaintenance |  |
| DatePlanifiee | datetime64[ns] | 0.0 | 2944 |  |  |  |  | écarter | décrit l'intervention |  |
| entiteEquipement | category | 72.2 | 38 |  |  |  |  | écarter | vide à 72 % | 15.5 |
| SOURCE | float64 | 100.0 | 0 |  |  |  |  | écarter | vide à 100 % |  |
| Equipement_Parent | string | 11.9 | 10860 |  |  |  |  | garder (voisinage) | 11,9 % manquants : parent connu seulement pour une partie des équipements | 5.9 |
| Alimente_par | string | 91.1 | 358 |  |  |  |  | écarter | vide à 91 % (décision de l'encadrant) | 3.0 |
