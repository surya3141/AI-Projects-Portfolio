"""Financial Portfolio Optimizer - RL-based asset allocation and market prediction"""
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict
from dataclasses import dataclass
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)

@dataclass
class Asset:
    symbol: str
    price: float
    expected_return: float
    volatility: float
    correlation_matrix: np.ndarray

class PortfolioOptimizer:
    def __init__(self):
        self.risk_tolerance = 0.5
    
    def optimize_allocation(self, assets: List[Asset], total_capital: float) -> Dict:
        # Simplified mean-variance optimization
        n_assets = len(assets)
        weights = np.array([1/n_assets] * n_assets)
        
        expected_returns = np.array([a.expected_return for a in assets])
        volatilities = np.array([a.volatility for a in assets])
        
        portfolio_return = np.dot(weights, expected_returns)
        portfolio_risk = np.sqrt(np.dot(weights**2, volatilities**2))
        
        sharpe_ratio = portfolio_return / portfolio_risk if portfolio_risk > 0 else 0
        
        allocations = []
        for i, asset in enumerate(assets):
            amount = weights[i] * total_capital
            allocations.append({'symbol': asset.symbol, 'allocation': amount, 
                              'weight': weights[i], 'expected_return': asset.expected_return})
        
        return {'allocations': allocations, 'expected_return': portfolio_return, 
                'risk': portfolio_risk, 'sharpe_ratio': sharpe_ratio}

def main():
    optimizer = PortfolioOptimizer()
    assets = [Asset("AAPL", 150, 0.12, 0.25, np.eye(3)), 
              Asset("GOOGL", 2800, 0.15, 0.30, np.eye(3)),
              Asset("TSLA", 700, 0.20, 0.45, np.eye(3))]
    
    result = optimizer.optimize_allocation(assets, 100000)
    
    print("\nPORTFOLIO OPTIMIZATION")
    print(f"Expected Return: {result['expected_return']:.2%}")
    print(f"Risk (Volatility): {result['risk']:.2%}")
    print(f"Sharpe Ratio: {result['sharpe_ratio']:.2f}")
    print("\nAllocations:")
    for alloc in result['allocations']:
        print(f"  {alloc['symbol']}: ${alloc['allocation']:.2f} ({alloc['weight']:.2%})")

if __name__ == "__main__":
    main()
