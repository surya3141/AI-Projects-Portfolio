"""Personalized Healthcare Recommender - Treatment optimization and drug interaction checking"""
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict
from dataclasses import dataclass
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)

@dataclass
class Patient:
    patient_id: str
    age: int
    conditions: List[str]
    medications: List[str]
    allergies: List[str]

class HealthcareRecommender:
    def __init__(self):
        self.drug_interactions = {'aspirin': ['warfarin'], 'ibuprofen': ['warfarin']}
        self.treatment_database = {'hypertension': ['ACE inhibitor', 'Beta blocker'], 'diabetes': ['Metformin', 'Insulin']}
    
    def recommend_treatment(self, patient: Patient) -> Dict:
        recommendations = []
        for condition in patient.conditions:
            if condition in self.treatment_database:
                for drug in self.treatment_database[condition]:
                    interactions = self._check_interactions(drug, patient.medications)
                    if not interactions:
                        recommendations.append({'drug': drug, 'condition': condition, 'safe': True})
        
        return {'patient_id': patient.patient_id, 'recommendations': recommendations, 
                'timestamp': datetime.now()}
    
    def _check_interactions(self, new_drug: str, current_meds: List[str]) -> List[str]:
        interactions = []
        if new_drug.lower() in self.drug_interactions:
            for med in current_meds:
                if med.lower() in self.drug_interactions[new_drug.lower()]:
                    interactions.append(med)
        return interactions

def main():
    recommender = HealthcareRecommender()
    patient = Patient("P001", 65, ['hypertension', 'diabetes'], ['aspirin'], ['penicillin'])
    result = recommender.recommend_treatment(patient)
    print("\nHEALTHCARE RECOMMENDATIONS")
    print(f"Patient: {result['patient_id']}")
    for rec in result['recommendations']:
        print(f"  {rec['drug']} for {rec['condition']}")

if __name__ == "__main__":
    main()
