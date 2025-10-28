"""
Smart Supply Chain Optimizer
ML-based demand forecasting, inventory optimization, and route planning system
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Product:
    """Product information"""
    product_id: str
    name: str
    category: str
    unit_cost: float
    storage_cost: float
    shelf_life_days: int
    weight: float
    volume: float


@dataclass
class Warehouse:
    """Warehouse information"""
    warehouse_id: str
    location: Tuple[float, float]  # (latitude, longitude)
    capacity: int
    current_inventory: Dict[str, int] = field(default_factory=dict)
    operating_cost: float = 0.0


@dataclass
class Order:
    """Customer order"""
    order_id: str
    customer_location: Tuple[float, float]
    products: Dict[str, int]  # product_id -> quantity
    priority: int  # 1-5, 5 being highest
    order_date: datetime
    delivery_deadline: datetime


class DemandForecaster(nn.Module):
    """LSTM-based demand forecasting model"""
    
    def __init__(self, input_dim: int = 10, hidden_dim: int = 128, num_layers: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )
        
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True
        )
        
        self.forecast_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # LSTM processing
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Self-attention
        attended, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Take last timestep
        last_output = attended[:, -1, :]
        
        # Forecast
        forecast = self.forecast_head(last_output)
        return forecast


class InventoryOptimizer:
    """Optimize inventory levels using dynamic programming"""
    
    def __init__(self, holding_cost: float = 0.1, shortage_cost: float = 5.0):
        self.holding_cost = holding_cost
        self.shortage_cost = shortage_cost
        
    def calculate_economic_order_quantity(self, 
                                         annual_demand: float,
                                         ordering_cost: float,
                                         holding_cost: float) -> float:
        """Calculate EOQ (Economic Order Quantity)"""
        eoq = np.sqrt((2 * annual_demand * ordering_cost) / holding_cost)
        return eoq
    
    def calculate_reorder_point(self,
                               daily_demand: float,
                               lead_time_days: int,
                               safety_stock: float) -> float:
        """Calculate reorder point"""
        return (daily_demand * lead_time_days) + safety_stock
    
    def calculate_safety_stock(self,
                              demand_std: float,
                              lead_time_days: int,
                              service_level: float = 0.95) -> float:
        """Calculate safety stock based on service level"""
        from scipy.stats import norm
        z_score = norm.ppf(service_level)
        safety_stock = z_score * demand_std * np.sqrt(lead_time_days)
        return safety_stock
    
    def optimize_inventory_levels(self,
                                  historical_demand: np.ndarray,
                                  product: Product,
                                  lead_time_days: int = 7) -> Dict:
        """Optimize inventory parameters"""
        # Calculate statistics
        daily_demand = np.mean(historical_demand)
        demand_std = np.std(historical_demand)
        annual_demand = daily_demand * 365
        
        # Calculate safety stock
        safety_stock = self.calculate_safety_stock(demand_std, lead_time_days)
        
        # Calculate EOQ
        ordering_cost = 100.0  # Simulated
        eoq = self.calculate_economic_order_quantity(
            annual_demand,
            ordering_cost,
            product.storage_cost
        )
        
        # Calculate reorder point
        reorder_point = self.calculate_reorder_point(
            daily_demand,
            lead_time_days,
            safety_stock
        )
        
        return {
            'eoq': eoq,
            'reorder_point': reorder_point,
            'safety_stock': safety_stock,
            'daily_demand': daily_demand,
            'demand_std': demand_std
        }


class RouteOptimizer:
    """Optimize delivery routes using genetic algorithm and TSP"""
    
    def __init__(self, population_size: int = 100, generations: int = 500):
        self.population_size = population_size
        self.generations = generations
        
    def calculate_distance(self, loc1: Tuple[float, float], 
                          loc2: Tuple[float, float]) -> float:
        """Calculate haversine distance between two coordinates"""
        lat1, lon1 = np.radians(loc1)
        lat2, lon2 = np.radians(loc2)
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        
        # Earth radius in kilometers
        r = 6371
        return c * r
    
    def create_distance_matrix(self, locations: List[Tuple[float, float]]) -> np.ndarray:
        """Create distance matrix for all locations"""
        n = len(locations)
        distance_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    distance_matrix[i][j] = self.calculate_distance(
                        locations[i], 
                        locations[j]
                    )
        
        return distance_matrix
    
    def nearest_neighbor_route(self, distance_matrix: np.ndarray, 
                               start: int = 0) -> List[int]:
        """Nearest neighbor heuristic for TSP"""
        n = distance_matrix.shape[0]
        unvisited = set(range(n))
        route = [start]
        unvisited.remove(start)
        
        current = start
        while unvisited:
            nearest = min(unvisited, key=lambda x: distance_matrix[current][x])
            route.append(nearest)
            unvisited.remove(nearest)
            current = nearest
        
        return route
    
    def two_opt_improvement(self, route: List[int], 
                           distance_matrix: np.ndarray) -> List[int]:
        """2-opt local search improvement"""
        improved = True
        best_route = route.copy()
        
        while improved:
            improved = False
            for i in range(1, len(route) - 2):
                for j in range(i + 1, len(route)):
                    if j - i == 1:
                        continue
                    
                    new_route = best_route.copy()
                    new_route[i:j] = reversed(new_route[i:j])
                    
                    if self.calculate_route_distance(new_route, distance_matrix) < \
                       self.calculate_route_distance(best_route, distance_matrix):
                        best_route = new_route
                        improved = True
        
        return best_route
    
    def calculate_route_distance(self, route: List[int], 
                                 distance_matrix: np.ndarray) -> float:
        """Calculate total route distance"""
        total_distance = 0
        for i in range(len(route) - 1):
            total_distance += distance_matrix[route[i]][route[i + 1]]
        return total_distance
    
    def optimize_routes(self, warehouse: Warehouse, 
                       orders: List[Order]) -> List[Dict]:
        """Optimize delivery routes"""
        # Create location list
        locations = [warehouse.location] + [order.customer_location for order in orders]
        
        # Create distance matrix
        distance_matrix = self.create_distance_matrix(locations)
        
        # Get initial route using nearest neighbor
        initial_route = self.nearest_neighbor_route(distance_matrix)
        
        # Improve with 2-opt
        optimized_route = self.two_opt_improvement(initial_route, distance_matrix)
        
        # Calculate route details
        total_distance = self.calculate_route_distance(optimized_route, distance_matrix)
        
        # Create route plan
        route_plan = []
        for i, location_idx in enumerate(optimized_route):
            if location_idx == 0:
                route_plan.append({
                    'stop': i,
                    'location': 'warehouse',
                    'coordinates': warehouse.location
                })
            else:
                order = orders[location_idx - 1]
                route_plan.append({
                    'stop': i,
                    'location': f'customer_{order.order_id}',
                    'coordinates': order.customer_location,
                    'order': order
                })
        
        return {
            'route': route_plan,
            'total_distance': total_distance,
            'estimated_time': total_distance / 50  # Assuming 50 km/h average speed
        }


class SupplyChainOptimizer:
    """Main supply chain optimization system"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        logger.info(f"Initializing Supply Chain Optimizer on {device}")
        
        self.demand_forecaster = DemandForecaster().to(device)
        self.inventory_optimizer = InventoryOptimizer()
        self.route_optimizer = RouteOptimizer()
        
        # Initialize data storage
        self.products: Dict[str, Product] = {}
        self.warehouses: Dict[str, Warehouse] = {}
        self.historical_data: Dict[str, List[float]] = defaultdict(list)
        
    def add_product(self, product: Product):
        """Add product to system"""
        self.products[product.product_id] = product
        logger.info(f"Added product: {product.name}")
    
    def add_warehouse(self, warehouse: Warehouse):
        """Add warehouse to system"""
        self.warehouses[warehouse.warehouse_id] = warehouse
        logger.info(f"Added warehouse: {warehouse.warehouse_id}")
    
    def forecast_demand(self, product_id: str, days_ahead: int = 30) -> np.ndarray:
        """Forecast demand for a product"""
        if product_id not in self.historical_data:
            logger.warning(f"No historical data for product {product_id}")
            return np.zeros(days_ahead)
        
        # Prepare input data (simulated features)
        historical = np.array(self.historical_data[product_id])
        
        # Create feature matrix (demand, day_of_week, month, trend, etc.)
        sequence_length = 30
        if len(historical) < sequence_length:
            return np.mean(historical) * np.ones(days_ahead)
        
        # Use last sequence for prediction
        recent_data = historical[-sequence_length:]
        features = np.column_stack([
            recent_data,
            np.arange(sequence_length),  # Trend
            np.sin(2 * np.pi * np.arange(sequence_length) / 7),  # Weekly seasonality
            np.cos(2 * np.pi * np.arange(sequence_length) / 7),
            np.sin(2 * np.pi * np.arange(sequence_length) / 365),  # Annual seasonality
            np.cos(2 * np.pi * np.arange(sequence_length) / 365),
            np.ones(sequence_length),  # Bias
            recent_data / np.max(recent_data) if np.max(recent_data) > 0 else recent_data,
            np.gradient(recent_data),  # Rate of change
            np.zeros(sequence_length)  # Padding to 10 features
        ])
        
        # Predict
        with torch.no_grad():
            input_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
            predictions = []
            
            for _ in range(days_ahead):
                pred = self.demand_forecaster(input_tensor)
                predictions.append(pred.item())
                
                # Update input for next prediction (rolling window)
                # In practice, you'd update all features
                new_demand = pred.item()
                input_tensor = torch.roll(input_tensor, -1, dims=1)
                input_tensor[0, -1, 0] = new_demand
        
        return np.array(predictions)
    
    def optimize_inventory(self, product_id: str) -> Dict:
        """Optimize inventory for a product"""
        if product_id not in self.products:
            raise ValueError(f"Product {product_id} not found")
        
        product = self.products[product_id]
        historical_demand = np.array(self.historical_data.get(product_id, [100] * 365))
        
        optimization = self.inventory_optimizer.optimize_inventory_levels(
            historical_demand,
            product
        )
        
        return optimization
    
    def allocate_orders(self, orders: List[Order]) -> Dict[str, List[Order]]:
        """Allocate orders to warehouses optimally"""
        allocation = defaultdict(list)
        
        for order in orders:
            # Find best warehouse (closest with sufficient inventory)
            best_warehouse = None
            min_distance = float('inf')
            
            for warehouse_id, warehouse in self.warehouses.items():
                # Check inventory availability
                can_fulfill = all(
                    warehouse.current_inventory.get(prod_id, 0) >= qty
                    for prod_id, qty in order.products.items()
                )
                
                if can_fulfill:
                    distance = self.route_optimizer.calculate_distance(
                        warehouse.location,
                        order.customer_location
                    )
                    
                    if distance < min_distance:
                        min_distance = distance
                        best_warehouse = warehouse_id
            
            if best_warehouse:
                allocation[best_warehouse].append(order)
            else:
                logger.warning(f"Cannot fulfill order {order.order_id}")
        
        return dict(allocation)
    
    def optimize_supply_chain(self, orders: List[Order]) -> Dict:
        """Complete supply chain optimization"""
        logger.info("Starting supply chain optimization")
        
        # Step 1: Forecast demand for all products
        forecasts = {}
        for product_id in self.products.keys():
            forecasts[product_id] = self.forecast_demand(product_id, days_ahead=30)
        
        # Step 2: Optimize inventory levels
        inventory_plans = {}
        for product_id in self.products.keys():
            inventory_plans[product_id] = self.optimize_inventory(product_id)
        
        # Step 3: Allocate orders to warehouses
        warehouse_allocations = self.allocate_orders(orders)
        
        # Step 4: Optimize routes for each warehouse
        route_plans = {}
        for warehouse_id, warehouse_orders in warehouse_allocations.items():
            if warehouse_orders:
                warehouse = self.warehouses[warehouse_id]
                route_plans[warehouse_id] = self.route_optimizer.optimize_routes(
                    warehouse,
                    warehouse_orders
                )
        
        # Calculate total metrics
        total_distance = sum(rp['total_distance'] for rp in route_plans.values())
        total_orders = len(orders)
        fulfilled_orders = sum(len(orders) for orders in warehouse_allocations.values())
        
        return {
            'demand_forecasts': forecasts,
            'inventory_plans': inventory_plans,
            'warehouse_allocations': warehouse_allocations,
            'route_plans': route_plans,
            'metrics': {
                'total_orders': total_orders,
                'fulfilled_orders': fulfilled_orders,
                'fulfillment_rate': fulfilled_orders / total_orders if total_orders > 0 else 0,
                'total_delivery_distance': total_distance,
                'avg_distance_per_order': total_distance / fulfilled_orders if fulfilled_orders > 0 else 0
            }
        }


def main():
    """Main execution"""
    # Initialize system
    optimizer = SupplyChainOptimizer()
    
    # Add products
    products = [
        Product("P001", "Laptop", "Electronics", 500, 2, 730, 2.5, 0.05),
        Product("P002", "Phone", "Electronics", 300, 1, 365, 0.3, 0.01),
        Product("P003", "Tablet", "Electronics", 400, 1.5, 545, 0.5, 0.02)
    ]
    
    for product in products:
        optimizer.add_product(product)
        # Add simulated historical data
        optimizer.historical_data[product.product_id] = list(
            np.random.poisson(100, 365) + 50 * np.sin(np.linspace(0, 4*np.pi, 365))
        )
    
    # Add warehouses
    warehouses = [
        Warehouse("W001", (40.7128, -74.0060), 10000, 
                 {"P001": 500, "P002": 1000, "P003": 300}, 5000),
        Warehouse("W002", (34.0522, -118.2437), 8000,
                 {"P001": 300, "P002": 800, "P003": 200}, 4500)
    ]
    
    for warehouse in warehouses:
        optimizer.add_warehouse(warehouse)
    
    # Create sample orders
    orders = [
        Order("O001", (40.7580, -73.9855), {"P001": 2, "P002": 5}, 3,
              datetime.now(), datetime.now() + timedelta(days=2)),
        Order("O002", (40.7489, -73.9680), {"P002": 3, "P003": 1}, 5,
              datetime.now(), datetime.now() + timedelta(days=1)),
        Order("O003", (40.6782, -73.9442), {"P001": 1, "P003": 2}, 2,
              datetime.now(), datetime.now() + timedelta(days=3))
    ]
    
    # Optimize
    results = optimizer.optimize_supply_chain(orders)
    
    # Display results
    print("\n" + "="*70)
    print("SUPPLY CHAIN OPTIMIZATION RESULTS")
    print("="*70)
    
    print("\n📊 Demand Forecasts (Next 30 Days):")
    for product_id, forecast in results['demand_forecasts'].items():
        print(f"  {product_id}: Avg {np.mean(forecast):.1f} units/day")
    
    print("\n📦 Inventory Optimization:")
    for product_id, plan in results['inventory_plans'].items():
        print(f"  {product_id}:")
        print(f"    EOQ: {plan['eoq']:.0f} units")
        print(f"    Reorder Point: {plan['reorder_point']:.0f} units")
        print(f"    Safety Stock: {plan['safety_stock']:.0f} units")
    
    print("\n🚚 Route Plans:")
    for warehouse_id, route_plan in results['route_plans'].items():
        print(f"  {warehouse_id}:")
        print(f"    Total Distance: {route_plan['total_distance']:.2f} km")
        print(f"    Estimated Time: {route_plan['estimated_time']:.2f} hours")
        print(f"    Stops: {len(route_plan['route'])}")
    
    print("\n📈 Overall Metrics:")
    metrics = results['metrics']
    print(f"  Total Orders: {metrics['total_orders']}")
    print(f"  Fulfilled Orders: {metrics['fulfilled_orders']}")
    print(f"  Fulfillment Rate: {metrics['fulfillment_rate']:.1%}")
    print(f"  Total Distance: {metrics['total_delivery_distance']:.2f} km")
    print(f"  Avg Distance/Order: {metrics['avg_distance_per_order']:.2f} km")
    print("="*70)


if __name__ == "__main__":
    main()
