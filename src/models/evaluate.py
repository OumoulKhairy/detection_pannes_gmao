"""Évaluation : seuil de décision, métriques de classification et graphiques (matrice de confusion, ROC, PR).

Les modèles produisent une probabilité de panne. Pour obtenir « panne / pas de panne » il faut un seuil :
on le choisit UNE fois sur la validation (celui qui maximise le F1) et on l'applique tel quel au test.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)

from settings.params import TOP_FRAC


def probabilites(modele, X):
    """Probabilité de panne (classe 1) prédite par le modèle."""
    return modele.predict_proba(X)[:, 1]


def choisir_seuil(y, p):
    """Seuil qui maximise le F1 de la classe « panne » sur (y, p) ; à calculer sur la validation."""
    prec, rap, seuils = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rap[:-1] / np.clip(prec[:-1] + rap[:-1], 1e-12, None)
    return float(seuils[np.argmax(f1)]) if len(seuils) else 0.5


def metriques(y, p, seuil):
    """Métriques à un seuil donné + métriques indépendantes du seuil (AUC) + utilité en liste d'alertes."""
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    n_top = max(1, int(len(y) * TOP_FRAC))
    top = np.argsort(-p)[:n_top]
    return {
        "f1": f1_score(y, pred, zero_division=0),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
        "pr_auc": average_precision_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
        "recall_top": y[top].sum() / max(1, y.sum()),          # part des pannes dans les TOP_FRAC alertes
        "precision_top": y[top].mean(),
        "seuil": seuil, "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def tracer_confusion(y, p, seuil, titre):
    """Matrice de confusion : vrais négatifs, faux positifs, faux négatifs, vrais positifs (nombre et %)."""
    pred = (np.asarray(p) >= seuil).astype(int)
    m = confusion_matrix(y, pred, labels=[0, 1])
    noms = np.array([["Vrais négatifs", "Faux positifs"], ["Faux négatifs", "Vrais positifs"]])
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{noms[i, j]}\n{m[i, j]:,}\n({m[i, j] / m.sum():.1%})".replace(",", " "),
                    ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1], ["Prédit : pas de panne", "Prédit : panne"])
    ax.set_yticks([0, 1], ["Réel : pas de panne", "Réel : panne"])
    ax.set_title(f"{titre}\nseuil = {seuil:.3f}")
    fig.tight_layout()
    return fig


def tracer_roc_pr(y, p, titre):
    """Courbes ROC et précision-rappel côte à côte."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    fpr, tpr, _ = roc_curve(y, p)
    a.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y, p):.3f}")
    a.plot([0, 1], [0, 1], "--", color="grey")
    a.set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs (rappel)", title="Courbe ROC")
    a.legend()
    prec, rap, _ = precision_recall_curve(y, p)
    b.plot(rap, prec, label=f"AP = {average_precision_score(y, p):.3f}")
    b.axhline(np.mean(y), ls="--", color="grey", label=f"hasard = {np.mean(y):.3f}")
    b.set(xlabel="Rappel", ylabel="Précision", title="Courbe précision-rappel")
    b.legend()
    fig.suptitle(titre)
    fig.tight_layout()
    return fig
