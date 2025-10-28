"""Retail Demand Forecasting Engine - Time-series analysis and dynamic pricing"""
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)

@dataclass
class SalesData:
    product_id: str
    date: datetime
    quantity_sold: int
    price: float
    promotion: bool

class DemandForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(10, 64, 2, batch_first=True)
        self.fc = nn.Linear(64, 7)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])

class RetailForecastingEngine:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = DemandForecaster().to(device)
    
    def forecast_demand(self, historical_sales: List[SalesData], days_ahead: int = 7) -> np.ndarray:
        forecast = np.array([np.mean([s.quantity_sold for s in historical_sales[-30:]]) for _ in range(days_ahead)])
        return forecast
    
    def optimize_pricing(self, product_id: str, current_price: float, demand_forecast: np.ndarray) -> Dict:
        avg_demand = np.mean(demand_forecast)
        if avg_demand > 100: optimal_price = current_price * 1.1
        elif avg_demand < 50: optimal_price = current_price * 0.9
        else: optimal_price = current_price
        
        return {'product_id': product_id, 'current_price': current_price, 
                'optimal_price': optimal_price, 'expected_revenue': optimal_price * avg_demand}

def main():
    engine = RetailForecastingEngine()
    sales = [SalesData("P001", datetime.now() - timedelta(days=i), 75 + np.random.randint(-20, 20), 29.99, False) for i in range(30)]
    forecast = engine.forecast_demand(sales, 7)
    pricing = engine.optimize_pricing("P001", 29.99, forecast)
    
    print("\nRETAIL DEMAND FORECASTING")
    print(f"7-Day Forecast: {forecast}")
    print(f"Optimal Price: ${pricing['optimal_price']:.2f}")
    print(f"Expected Revenue: ${pricing['expected_revenue']:.2f}")

if __name__ == "__main__":
    main()
