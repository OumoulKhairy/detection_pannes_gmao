from datetime import date

from pydantic import BaseModel, Field


class Equipement(BaseModel):
    codeEquipement: str = Field(..., examples=["LM2501MBALLRXBT"])
    date_coupure: date = Field(..., description="Dernier jour du mois pour lequel on veut la prédiction", examples=["2025-11-30"])


class PredictRequest(BaseModel):
    equipements: list[Equipement] = Field(..., min_length=1, max_length=500)
    expliquer: bool = Field(True, description="Ajoute une phrase qui dit quelles variables font monter le risque")
