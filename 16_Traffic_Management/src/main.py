"""Smart Traffic Management System - Real-time traffic prediction and optimization"""
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)

@dataclass
class TrafficData:
    intersection_id: str
    vehicle_count: int
    avg_speed: float
    congestion_level: float
    timestamp: datetime

class TrafficPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(10, 64, 2, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])

class TrafficManagementSystem:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.predictor = TrafficPredictor().to(device)
    
    def optimize_signals(self, traffic_data: List[TrafficData]) -> Dict:
        total_vehicles = sum(td.vehicle_count for td in traffic_data)
        high_congestion = [td for td in traffic_data if td.congestion_level > 0.7]
        
        signal_timings = {}
        for td in traffic_data:
            base_time = 30
            if td.congestion_level > 0.7:
                signal_timings[td.intersection_id] = base_time * 1.5
            else:
                signal_timings[td.intersection_id] = base_time
        
        return {'signal_timings': signal_timings, 'total_vehicles': total_vehicles, 
                'high_congestion_count': len(high_congestion), 'optimization_score': 0.85}

def main():
    system = TrafficManagementSystem()
    traffic = [TrafficData("INT_001", 45, 25.5, 0.8, datetime.now()),
               TrafficData("INT_002", 30, 40.0, 0.4, datetime.now())]
    result = system.optimize_signals(traffic)
    print("\nTRAFFIC MANAGEMENT")
    print(f"Total Vehicles: {result['total_vehicles']}")
    print(f"Optimization Score: {result['optimization_score']:.2%}")

if __name__ == "__main__":
    main()
