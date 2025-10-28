"""
Energy Grid Optimization System
Renewable energy forecasting, load balancing, and smart grid management with RL
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EnergySource:
    source_id: str
    source_type: str  # solar, wind, hydro, nuclear, coal
    capacity_mw: float
    current_output_mw: float
    cost_per_mwh: float
    carbon_intensity: float  # kg CO2/MWh


@dataclass
class LoadData:
    timestamp: datetime
    load_mw: float
    temperature: float
    is_peak_hour: bool


class DemandForecaster(nn.Module):
    """Forecast energy demand"""
    
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(10, 128, 2, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 24)  # 24 hour forecast
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


class RenewableEnergyPredictor(nn.Module):
    """Predict renewable energy generation"""
    
    def __init__(self):
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(15, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.predictor(x)


class GridOptimizer:
    """Optimize energy grid operations"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.demand_forecaster = DemandForecaster().to(device)
        self.renewable_predictor = RenewableEnergyPredictor().to(device)
        
        self.energy_storage = 0.0  # MWh
        self.storage_capacity = 1000.0  # MWh
        
    def optimize_dispatch(self, sources: List[EnergySource], demand_mw: float) -> Dict:
        """Optimize energy source dispatch"""
        # Sort sources by cost and carbon intensity
        sorted_sources = sorted(sources, key=lambda x: (x.cost_per_mwh, x.carbon_intensity))
        
        dispatch_plan = []
        remaining_demand = demand_mw
        total_cost = 0
        total_carbon = 0
        
        for source in sorted_sources:
            if remaining_demand <= 0:
                break
            
            dispatch_amount = min(source.capacity_mw, remaining_demand)
            dispatch_plan.append({
                'source_id': source.source_id,
                'source_type': source.source_type,
                'dispatch_mw': dispatch_amount,
                'cost': dispatch_amount * source.cost_per_mwh,
                'carbon': dispatch_amount * source.carbon_intensity
            })
            
            remaining_demand -= dispatch_amount
            total_cost += dispatch_amount * source.cost_per_mwh
            total_carbon += dispatch_amount * source.carbon_intensity
        
        # Use storage if needed
        storage_used = 0
        if remaining_demand > 0 and self.energy_storage > 0:
            storage_used = min(remaining_demand, self.energy_storage)
            self.energy_storage -= storage_used
            remaining_demand -= storage_used
        
        return {
            'dispatch_plan': dispatch_plan,
            'total_cost': total_cost,
            'total_carbon_kg': total_carbon,
            'storage_used_mwh': storage_used,
            'unmet_demand_mw': max(0, remaining_demand),
            'efficiency': 1 - (remaining_demand / demand_mw) if demand_mw > 0 else 1.0
        }
    
    def forecast_demand(self, historical_data: np.ndarray) -> np.ndarray:
        """Forecast future demand"""
        # Simulate features
        features = torch.FloatTensor(historical_data[-168:].reshape(1, 168, -1)).to(self.device)
        
        with torch.no_grad():
            forecast = self.demand_forecaster(features)
        
        return forecast.cpu().numpy()[0]
    
    def predict_renewable_output(self, weather_data: Dict) -> float:
        """Predict renewable energy output"""
        features = torch.FloatTensor([
            weather_data.get('temperature', 20) / 50,
            weather_data.get('wind_speed', 5) / 30,
            weather_data.get('solar_irradiance', 800) / 1000,
            weather_data.get('cloud_cover', 0.3),
            weather_data.get('humidity', 60) / 100
        ] + [0] * 10).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output_ratio = self.renewable_predictor(features)
        
        return output_ratio.item()


def main():
    """Main execution"""
    optimizer = GridOptimizer()
    
    # Define energy sources
    sources = [
        EnergySource("S1", "solar", 500, 300, 30, 0),
        EnergySource("S2", "wind", 400, 250, 35, 0),
        EnergySource("S3", "hydro", 300, 280, 40, 5),
        EnergySource("S4", "nuclear", 1000, 900, 45, 12),
        EnergySource("S5", "coal", 800, 700, 50, 820)
    ]
    
    # Current demand
    current_demand = 2500  # MW
    
    # Optimize dispatch
    result = optimizer.optimize_dispatch(sources, current_demand)
    
    print("\n" + "="*70)
    print("ENERGY GRID OPTIMIZATION")
    print("="*70)
    print(f"\nTotal Demand: {current_demand} MW")
    print(f"\nDispatch Plan:")
    
    for plan in result['dispatch_plan']:
        print(f"\n  {plan['source_type'].upper()} ({plan['source_id']})")
        print(f"    Dispatch: {plan['dispatch_mw']:.1f} MW")
        print(f"    Cost: ${plan['cost']:.2f}")
        print(f"    Carbon: {plan['carbon']:.1f} kg CO2")
    
    print(f"\nTotal Cost: ${result['total_cost']:.2f}")
    print(f"Total Carbon: {result['total_carbon_kg']:.1f} kg CO2")
    print(f"Efficiency: {result['efficiency']:.2%}")
    print(f"Storage Used: {result['storage_used_mwh']:.1f} MWh")
    
    if result['unmet_demand_mw'] > 0:
        print(f"⚠️ Unmet Demand: {result['unmet_demand_mw']:.1f} MW")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
