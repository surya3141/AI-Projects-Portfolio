"""
Industrial Predictive Maintenance System
IoT sensor data analysis, failure prediction, and maintenance scheduling
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HealthStatus(Enum):
    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"
    FAILED = "failed"


@dataclass
class Sensor:
    sensor_id: str
    sensor_type: str  # temperature, vibration, pressure, current
    location: str
    unit: str


@dataclass
class SensorReading:
    sensor_id: str
    timestamp: datetime
    value: float
    anomaly_score: float = 0.0


class TimeSeriesEncoder(nn.Module):
    """LSTM encoder for time series data"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2,
            bidirectional=True
        )
        self.attention = nn.MultiheadAttention(hidden_dim * 2, num_heads=8, batch_first=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        attended, _ = self.attention(lstm_out, lstm_out, lstm_out)
        return attended[:, -1, :]


class FailurePredictionNetwork(nn.Module):
    """Predict equipment failure probability"""
    
    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 3)  # Time to failure bins: <7days, 7-30days, >30days
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.predictor(x)


class AnomalyDetector(nn.Module):
    """Autoencoder for anomaly detection"""
    
    def __init__(self, input_dim: int = 50):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded, encoded


class RemainingUsefulLife(nn.Module):
    """Estimate remaining useful life (RUL)"""
    
    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.rul_estimator = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Output: 0-1, representing percentage of useful life remaining
        return self.rul_estimator(x)


class MaintenanceScheduler:
    """Optimize maintenance scheduling"""
    
    def __init__(self):
        self.scheduled_maintenance: List[Dict] = []
        
    def schedule_maintenance(self,
                           equipment_id: str,
                           urgency: float,
                           estimated_hours: float,
                           available_technicians: int) -> Dict:
        """Schedule maintenance task"""
        # Determine priority based on urgency
        if urgency > 0.8:
            priority = "critical"
            schedule_within_hours = 4
        elif urgency > 0.5:
            priority = "high"
            schedule_within_hours = 24
        else:
            priority = "medium"
            schedule_within_hours = 72
        
        scheduled_time = datetime.now() + timedelta(hours=schedule_within_hours)
        
        maintenance_task = {
            'equipment_id': equipment_id,
            'priority': priority,
            'urgency_score': urgency,
            'scheduled_time': scheduled_time,
            'estimated_hours': estimated_hours,
            'status': 'scheduled'
        }
        
        self.scheduled_maintenance.append(maintenance_task)
        return maintenance_task
    
    def optimize_schedule(self, tasks: List[Dict]) -> List[Dict]:
        """Optimize maintenance schedule to minimize downtime"""
        # Sort by urgency and dependency
        sorted_tasks = sorted(tasks, key=lambda x: (-x['urgency_score'], x['estimated_hours']))
        
        optimized_schedule = []
        current_time = datetime.now()
        
        for task in sorted_tasks:
            # Schedule with minimal overlap
            task['optimized_start_time'] = current_time
            task['optimized_end_time'] = current_time + timedelta(hours=task['estimated_hours'])
            optimized_schedule.append(task)
            current_time = task['optimized_end_time']
        
        return optimized_schedule


class PredictiveMaintenanceSystem:
    """Complete predictive maintenance system"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        logger.info(f"Initializing Predictive Maintenance System on {device}")
        
        # AI models
        self.time_series_encoder = TimeSeriesEncoder(input_dim=10).to(device)
        self.failure_predictor = FailurePredictionNetwork().to(device)
        self.anomaly_detector = AnomalyDetector().to(device)
        self.rul_estimator = RemainingUsefulLife().to(device)
        
        # Scheduler
        self.scheduler = MaintenanceScheduler()
        
        # Data storage
        self.sensors: Dict[str, Sensor] = {}
        self.sensor_history: Dict[str, List[SensorReading]] = {}
        self.equipment_health: Dict[str, HealthStatus] = {}
        
    def register_sensor(self, sensor: Sensor):
        """Register a new sensor"""
        self.sensors[sensor.sensor_id] = sensor
        self.sensor_history[sensor.sensor_id] = []
        
    def record_reading(self, reading: SensorReading):
        """Record sensor reading"""
        self.sensor_history[reading.sensor_id].append(reading)
        
    def prepare_time_series(self, sensor_id: str, window_size: int = 100) -> torch.Tensor:
        """Prepare time series data for model"""
        readings = self.sensor_history.get(sensor_id, [])[-window_size:]
        
        if len(readings) < window_size:
            # Pad with zeros
            padding = [0.0] * (window_size - len(readings))
            values = padding + [r.value for r in readings]
        else:
            values = [r.value for r in readings]
        
        # Create features: value, rolling mean, rolling std, etc.
        features = []
        for i in range(window_size):
            window = values[max(0, i-10):i+1]
            features.append([
                values[i],
                np.mean(window),
                np.std(window) if len(window) > 1 else 0,
                max(window) - min(window) if window else 0,
                values[i] - values[i-1] if i > 0 else 0,
                np.percentile(window, 25) if window else 0,
                np.percentile(window, 75) if window else 0,
                len([x for x in window if x > np.mean(window)]) / len(window) if window else 0,
                i / window_size,  # Position encoding
                0  # Padding
            ])
        
        return torch.FloatTensor(features).unsqueeze(0).to(self.device)
    
    def detect_anomalies(self, equipment_id: str) -> Dict:
        """Detect anomalies in equipment"""
        # Get all sensors for equipment
        equipment_sensors = [
            sid for sid, s in self.sensors.items()
            if s.location == equipment_id
        ]
        
        anomalies = []
        max_anomaly_score = 0.0
        
        for sensor_id in equipment_sensors:
            if not self.sensor_history[sensor_id]:
                continue
            
            # Get recent reading
            recent_reading = self.sensor_history[sensor_id][-1]
            recent_values = [r.value for r in self.sensor_history[sensor_id][-50:]]
            
            if len(recent_values) < 10:
                continue
            
            # Prepare features
            features = torch.FloatTensor([
                recent_reading.value,
                np.mean(recent_values),
                np.std(recent_values),
                max(recent_values) - min(recent_values),
                recent_reading.value - np.mean(recent_values),
            ] + [0] * 45).unsqueeze(0).to(self.device)
            
            # Detect anomaly
            with torch.no_grad():
                reconstructed, _ = self.anomaly_detector(features)
                reconstruction_error = torch.mean((reconstructed - features) ** 2).item()
            
            anomaly_score = min(reconstruction_error * 10, 1.0)
            max_anomaly_score = max(max_anomaly_score, anomaly_score)
            
            if anomaly_score > 0.5:
                anomalies.append({
                    'sensor_id': sensor_id,
                    'sensor_type': self.sensors[sensor_id].sensor_type,
                    'anomaly_score': anomaly_score,
                    'current_value': recent_reading.value,
                    'expected_range': (np.mean(recent_values) - 2*np.std(recent_values),
                                     np.mean(recent_values) + 2*np.std(recent_values))
                })
        
        return {
            'equipment_id': equipment_id,
            'anomaly_detected': len(anomalies) > 0,
            'max_anomaly_score': max_anomaly_score,
            'anomalies': anomalies
        }
    
    def predict_failure(self, equipment_id: str) -> Dict:
        """Predict equipment failure"""
        # Get sensors for equipment
        equipment_sensors = [
            sid for sid, s in self.sensors.items()
            if s.location == equipment_id
        ]
        
        if not equipment_sensors:
            return {'error': 'No sensors for equipment'}
        
        # Encode time series from all sensors
        encoded_features = []
        for sensor_id in equipment_sensors:
            time_series = self.prepare_time_series(sensor_id)
            with torch.no_grad():
                encoded = self.time_series_encoder(time_series)
                encoded_features.append(encoded)
        
        # Combine features
        combined_features = torch.mean(torch.stack(encoded_features), dim=0)
        
        # Predict failure
        with torch.no_grad():
            failure_logits = self.failure_predictor(combined_features)
            failure_probs = torch.softmax(failure_logits, dim=-1)
            
            # Estimate RUL
            rul = self.rul_estimator(combined_features)
        
        # Determine health status
        prob_imminent = failure_probs[0, 0].item()  # <7 days
        prob_soon = failure_probs[0, 1].item()  # 7-30 days
        
        if prob_imminent > 0.6:
            health_status = HealthStatus.CRITICAL
        elif prob_imminent > 0.3 or prob_soon > 0.5:
            health_status = HealthStatus.WARNING
        else:
            health_status = HealthStatus.HEALTHY
        
        self.equipment_health[equipment_id] = health_status
        
        return {
            'equipment_id': equipment_id,
            'health_status': health_status.value,
            'failure_probability': {
                'imminent': prob_imminent,
                'soon': prob_soon,
                'later': failure_probs[0, 2].item()
            },
            'remaining_useful_life_pct': rul.item() * 100,
            'estimated_days_remaining': int(rul.item() * 365),
            'recommendation': self._generate_recommendation(health_status, rul.item())
        }
    
    def _generate_recommendation(self, health_status: HealthStatus, rul: float) -> str:
        """Generate maintenance recommendation"""
        if health_status == HealthStatus.CRITICAL:
            return "URGENT: Schedule immediate maintenance. Equipment failure imminent."
        elif health_status == HealthStatus.WARNING:
            return "WARNING: Schedule maintenance within 7 days. Monitor closely."
        elif rul < 0.3:
            return "ADVISORY: Plan maintenance within 30 days."
        else:
            return "NORMAL: Continue regular monitoring."
    
    def comprehensive_analysis(self, equipment_id: str) -> Dict:
        """Complete equipment analysis"""
        logger.info(f"Analyzing equipment: {equipment_id}")
        
        # Anomaly detection
        anomaly_report = self.detect_anomalies(equipment_id)
        
        # Failure prediction
        failure_report = self.predict_failure(equipment_id)
        
        # Schedule maintenance if needed
        maintenance_task = None
        if failure_report['health_status'] in ['critical', 'warning']:
            urgency = failure_report['failure_probability']['imminent']
            maintenance_task = self.scheduler.schedule_maintenance(
                equipment_id,
                urgency,
                estimated_hours=4.0,
                available_technicians=3
            )
        
        return {
            'equipment_id': equipment_id,
            'timestamp': datetime.now(),
            'anomaly_report': anomaly_report,
            'failure_prediction': failure_report,
            'maintenance_task': maintenance_task
        }


def main():
    """Main execution"""
    # Initialize system
    system = PredictiveMaintenanceSystem()
    
    # Register sensors
    sensors = [
        Sensor("S001", "temperature", "PUMP_001", "°C"),
        Sensor("S002", "vibration", "PUMP_001", "mm/s"),
        Sensor("S003", "pressure", "PUMP_001", "bar"),
        Sensor("S004", "current", "PUMP_001", "A"),
    ]
    
    for sensor in sensors:
        system.register_sensor(sensor)
    
    # Simulate sensor readings
    np.random.seed(42)
    for hour in range(100):
        timestamp = datetime.now() - timedelta(hours=100-hour)
        
        # Normal operation with gradual degradation
        degradation_factor = 1 + (hour / 100) * 0.3
        
        system.record_reading(SensorReading(
            "S001", timestamp, 50 + np.random.normal(0, 2) * degradation_factor
        ))
        system.record_reading(SensorReading(
            "S002", timestamp, 2.5 + np.random.normal(0, 0.5) * degradation_factor
        ))
        system.record_reading(SensorReading(
            "S003", timestamp, 6.0 + np.random.normal(0, 0.3) * degradation_factor
        ))
        system.record_reading(SensorReading(
            "S004", timestamp, 15 + np.random.normal(0, 1) * degradation_factor
        ))
    
    # Analyze equipment
    analysis = system.comprehensive_analysis("PUMP_001")
    
    # Display results
    print("\n" + "="*70)
    print("PREDICTIVE MAINTENANCE ANALYSIS")
    print("="*70)
    print(f"\nEquipment: {analysis['equipment_id']}")
    print(f"Analysis Time: {analysis['timestamp']}")
    
    print("\n🔍 Anomaly Detection:")
    anomaly_report = analysis['anomaly_report']
    print(f"  Status: {'⚠️ ANOMALY DETECTED' if anomaly_report['anomaly_detected'] else '✅ Normal'}")
    print(f"  Max Anomaly Score: {anomaly_report['max_anomaly_score']:.2%}")
    
    if anomaly_report['anomalies']:
        print("  Detected Anomalies:")
        for anomaly in anomaly_report['anomalies']:
            print(f"    - {anomaly['sensor_type']}: Score {anomaly['anomaly_score']:.2%}")
            print(f"      Current: {anomaly['current_value']:.2f}")
            print(f"      Expected: {anomaly['expected_range'][0]:.2f} - {anomaly['expected_range'][1]:.2f}")
    
    print("\n⚙️ Failure Prediction:")
    failure_report = analysis['failure_prediction']
    print(f"  Health Status: {failure_report['health_status'].upper()}")
    print(f"  Failure Probability:")
    print(f"    Imminent (<7 days): {failure_report['failure_probability']['imminent']:.2%}")
    print(f"    Soon (7-30 days): {failure_report['failure_probability']['soon']:.2%}")
    print(f"    Later (>30 days): {failure_report['failure_probability']['later']:.2%}")
    print(f"  Remaining Useful Life: {failure_report['remaining_useful_life_pct']:.1f}%")
    print(f"  Estimated Days Remaining: {failure_report['estimated_days_remaining']}")
    print(f"  Recommendation: {failure_report['recommendation']}")
    
    if analysis['maintenance_task']:
        print("\n🔧 Scheduled Maintenance:")
        task = analysis['maintenance_task']
        print(f"  Priority: {task['priority'].upper()}")
        print(f"  Urgency Score: {task['urgency_score']:.2%}")
        print(f"  Scheduled Time: {task['scheduled_time']}")
        print(f"  Estimated Duration: {task['estimated_hours']} hours")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
