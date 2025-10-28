"""Smart Building Management - Energy optimization and HVAC control"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List
from dataclasses import dataclass
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)

@dataclass
class BuildingData:
    timestamp: datetime
    temperature: float
    occupancy: int
    hvac_status: bool
    energy_consumption: float

class SmartBuildingSystem:
    def __init__(self):
        self.target_temperature = 22.0
        self.comfort_range = 2.0
    
    def optimize_hvac(self, current_data: BuildingData, forecast: Dict) -> Dict:
        temp_diff = abs(current_data.temperature - self.target_temperature)
        
        if temp_diff > self.comfort_range:
            hvac_action = 'adjust'
            target_temp = self.target_temperature
        else:
            hvac_action = 'maintain'
            target_temp = current_data.temperature
        
        # Energy optimization
        if current_data.occupancy == 0:
            hvac_action = 'eco_mode'
        
        energy_saved = current_data.energy_consumption * 0.15 if hvac_action == 'eco_mode' else 0
        
        return {'action': hvac_action, 'target_temperature': target_temp, 
                'energy_saved_kwh': energy_saved, 'comfort_score': 0.9}
    
    def predict_occupancy(self, historical_data: List[BuildingData]) -> Dict:
        avg_occupancy = np.mean([d.occupancy for d in historical_data])
        peak_hours = [h for h, d in enumerate(historical_data) if d.occupancy > avg_occupancy]
        
        return {'predicted_occupancy': avg_occupancy, 'peak_hours': peak_hours}

def main():
    system = SmartBuildingSystem()
    current = BuildingData(datetime.now(), 25.0, 50, True, 45.0)
    result = system.optimize_hvac(current, {})
    
    print("\nSMART BUILDING MANAGEMENT")
    print(f"HVAC Action: {result['action'].upper()}")
    print(f"Target Temperature: {result['target_temperature']}°C")
    print(f"Energy Saved: {result['energy_saved_kwh']:.2f} kWh")
    print(f"Comfort Score: {result['comfort_score']:.2%}")

if __name__ == "__main__":
    main()
