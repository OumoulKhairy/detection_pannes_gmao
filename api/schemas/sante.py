from datetime import date          # type "date"
from pydantic import BaseModel     # base de tous les schémas

class Sante(BaseModel):            # forme exacte de la réponse de /health
    statut: str                    # "ok" si l'API tourne
    modele: str                    # ex. "ModeleRSF"
    horizon_max_jours: int         # jusqu'où le modèle prédit (365)
    date_reference: date           # date des données (31/01/2026)
    equipements: int               # nombre d'équipements suivis
    ot: int                        # nombre d'OT chargés