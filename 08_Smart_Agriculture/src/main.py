"""
Smart Agriculture Monitoring System
Satellite imagery analysis, crop disease detection, yield prediction, irrigation optimization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CropHealth(Enum):
    HEALTHY = "healthy"
    STRESSED = "stressed"
    DISEASED = "diseased"
    CRITICAL = "critical"


@dataclass
class Field:
    field_id: str
    location: Tuple[float, float]
    area_hectares: float
    crop_type: str
    soil_type: str
    irrigation_system: str


@dataclass
class SensorData:
    timestamp: datetime
    temperature: float
    humidity: float
    soil_moisture: float
    soil_ph: float
    rainfall: float
    ndvi: float  # Normalized Difference Vegetation Index


class SatelliteImageAnalyzer(nn.Module):
    """Analyze satellite imagery for crop health"""
    
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 64, 3, padding=1),  # 4 channels: RGB + NIR
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 4)  # Health classes
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return self.classifier(features)


class DiseaseDetector(nn.Module):
    """Detect crop diseases from images"""
    
    def __init__(self, num_diseases: int = 20):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        self.disease_classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_diseases)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        return self.disease_classifier(features)


class YieldPredictor(nn.Module):
    """Predict crop yield based on multiple factors"""
    
    def __init__(self, input_dim: int = 30):
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.ReLU()  # Ensure positive yield
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.predictor(x)


class IrrigationOptimizer:
    """Optimize irrigation schedules"""
    
    def __init__(self):
        self.crop_water_requirements = {
            'wheat': 450,  # mm per season
            'rice': 1200,
            'corn': 600,
            'cotton': 700,
            'soybean': 500
        }
        
    def calculate_et0(self, temperature: float, humidity: float, wind_speed: float = 2.0) -> float:
        """Calculate reference evapotranspiration (simplified Penman-Monteith)"""
        # Simplified ET0 calculation
        et0 = 0.0023 * (temperature + 17.8) * np.sqrt(max(temperature - humidity, 0)) * 0.408
        return max(et0, 0)
    
    def calculate_crop_water_need(self, crop_type: str, growth_stage: float, et0: float) -> float:
        """Calculate crop water requirement"""
        # Crop coefficient varies by growth stage
        if growth_stage < 0.25:
            kc = 0.4  # Initial
        elif growth_stage < 0.5:
            kc = 0.7  # Development
        elif growth_stage < 0.75:
            kc = 1.15  # Mid-season
        else:
            kc = 0.6  # Late season
        
        # ETc = ET0 * Kc
        return et0 * kc
    
    def optimize_irrigation(self, field: Field, sensor_data: SensorData, growth_stage: float) -> Dict:
        """Optimize irrigation for field"""
        # Calculate evapotranspiration
        et0 = self.calculate_et0(sensor_data.temperature, sensor_data.humidity)
        
        # Calculate crop water need
        crop_water_need = self.calculate_crop_water_need(field.crop_type, growth_stage, et0)
        
        # Consider current soil moisture
        moisture_deficit = max(0, 0.8 - sensor_data.soil_moisture)  # Target 80% field capacity
        
        # Calculate irrigation amount
        irrigation_needed = (crop_water_need + moisture_deficit * 100) * field.area_hectares
        
        # Efficiency factor based on irrigation system
        efficiency = {
            'drip': 0.9,
            'sprinkler': 0.75,
            'flood': 0.60
        }.get(field.irrigation_system, 0.7)
        
        actual_water_needed = irrigation_needed / efficiency
        
        # Schedule recommendation
        if moisture_deficit > 0.3:
            urgency = "immediate"
            schedule_hours = 0
        elif moisture_deficit > 0.15:
            urgency = "within_24h"
            schedule_hours = 12
        else:
            urgency = "routine"
            schedule_hours = 48
        
        return {
            'field_id': field.field_id,
            'irrigation_needed_mm': irrigation_needed,
            'water_volume_m3': actual_water_needed * 10,  # Convert mm to m3
            'urgency': urgency,
            'schedule_in_hours': schedule_hours,
            'duration_hours': actual_water_needed / (field.area_hectares * 10),
            'cost_estimate': actual_water_needed * 0.5,  # $0.5 per m3
            'efficiency': efficiency
        }


class WeatherForecaster:
    """Forecast weather patterns for agriculture"""
    
    def __init__(self):
        self.historical_data = []
        
    def predict_rainfall(self, days_ahead: int = 7) -> List[float]:
        """Predict rainfall for next n days"""
        # Simulated forecast
        base_rainfall = np.random.exponential(5, days_ahead)
        return [max(0, r) for r in base_rainfall]
    
    def predict_temperature(self, days_ahead: int = 7) -> List[Tuple[float, float]]:
        """Predict temperature range"""
        base_temp = 25 + np.random.normal(0, 5, days_ahead)
        temp_range = [(t - 5, t + 5) for t in base_temp]
        return temp_range
    
    def assess_risk(self, days_ahead: int = 7) -> Dict:
        """Assess weather-related risks"""
        rainfall = self.predict_rainfall(days_ahead)
        temps = self.predict_temperature(days_ahead)
        
        # Risk factors
        heavy_rain_days = sum(1 for r in rainfall if r > 50)
        frost_risk = sum(1 for t_min, _ in temps if t_min < 0)
        heat_stress_days = sum(1 for _, t_max in temps if t_max > 35)
        
        risk_score = (heavy_rain_days * 0.3 + frost_risk * 0.5 + heat_stress_days * 0.2) / days_ahead
        
        return {
            'risk_level': 'high' if risk_score > 0.3 else 'medium' if risk_score > 0.15 else 'low',
            'heavy_rain_days': heavy_rain_days,
            'frost_risk_days': frost_risk,
            'heat_stress_days': heat_stress_days,
            'recommendations': self._generate_weather_recommendations(heavy_rain_days, frost_risk, heat_stress_days)
        }
    
    def _generate_weather_recommendations(self, heavy_rain: int, frost: int, heat: int) -> List[str]:
        """Generate weather-based recommendations"""
        recs = []
        if heavy_rain > 0:
            recs.append("Delay irrigation and fertilizer application")
        if frost > 0:
            recs.append("Prepare frost protection measures")
        if heat > 0:
            recs.append("Increase irrigation frequency")
        return recs


class SmartAgricultureSystem:
    """Complete smart agriculture monitoring system"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        logger.info(f"Initializing Smart Agriculture System on {device}")
        
        # AI models
        self.satellite_analyzer = SatelliteImageAnalyzer().to(device)
        self.disease_detector = DiseaseDetector().to(device)
        self.yield_predictor = YieldPredictor().to(device)
        
        # Optimization tools
        self.irrigation_optimizer = IrrigationOptimizer()
        self.weather_forecaster = WeatherForecaster()
        
        # Data storage
        self.fields: Dict[str, Field] = {}
        self.sensor_history: Dict[str, List[SensorData]] = {}
        
        # Disease database
        self.disease_database = {
            0: {'name': 'Healthy', 'treatment': 'None required'},
            1: {'name': 'Leaf Blight', 'treatment': 'Fungicide application'},
            2: {'name': 'Root Rot', 'treatment': 'Improve drainage, reduce watering'},
            3: {'name': 'Rust', 'treatment': 'Apply copper-based fungicide'},
            4: {'name': 'Powdery Mildew', 'treatment': 'Sulfur spray'},
        }
        
    def register_field(self, field: Field):
        """Register a new field"""
        self.fields[field.field_id] = field
        self.sensor_history[field.field_id] = []
        logger.info(f"Registered field: {field.field_id}")
        
    def record_sensor_data(self, field_id: str, data: SensorData):
        """Record sensor data"""
        if field_id in self.sensor_history:
            self.sensor_history[field_id].append(data)
        
    def analyze_crop_health(self, field_id: str, image: torch.Tensor = None) -> Dict:
        """Analyze crop health from satellite imagery"""
        if image is None:
            # Simulate satellite image
            image = torch.randn(1, 4, 224, 224).to(self.device)
        
        with torch.no_grad():
            health_logits = self.satellite_analyzer(image)
            health_probs = F.softmax(health_logits, dim=-1)
            health_class = torch.argmax(health_probs, dim=-1).item()
        
        health_status = ['healthy', 'stressed', 'diseased', 'critical'][health_class]
        confidence = health_probs[0, health_class].item()
        
        return {
            'field_id': field_id,
            'health_status': health_status,
            'confidence': confidence,
            'health_scores': {
                'healthy': health_probs[0, 0].item(),
                'stressed': health_probs[0, 1].item(),
                'diseased': health_probs[0, 2].item(),
                'critical': health_probs[0, 3].item()
            },
            'timestamp': datetime.now()
        }
    
    def detect_diseases(self, field_id: str, crop_image: torch.Tensor = None) -> Dict:
        """Detect crop diseases"""
        if crop_image is None:
            crop_image = torch.randn(1, 3, 224, 224).to(self.device)
        
        with torch.no_grad():
            disease_logits = self.disease_detector(crop_image)
            disease_probs = F.softmax(disease_logits, dim=-1)
            top_diseases = torch.topk(disease_probs, k=3)
        
        detected_diseases = []
        for prob, idx in zip(top_diseases.values[0], top_diseases.indices[0]):
            disease_id = idx.item() % len(self.disease_database)
            if prob.item() > 0.1:
                disease_info = self.disease_database[disease_id]
                detected_diseases.append({
                    'disease': disease_info['name'],
                    'probability': prob.item(),
                    'treatment': disease_info['treatment']
                })
        
        return {
            'field_id': field_id,
            'diseases_detected': detected_diseases,
            'requires_treatment': any(d['probability'] > 0.5 for d in detected_diseases),
            'timestamp': datetime.now()
        }
    
    def predict_yield(self, field_id: str) -> Dict:
        """Predict crop yield"""
        field = self.fields[field_id]
        sensor_data = self.sensor_history.get(field_id, [])
        
        # Prepare features
        if sensor_data:
            recent_data = sensor_data[-30:]  # Last 30 readings
            features = [
                np.mean([d.temperature for d in recent_data]),
                np.mean([d.humidity for d in recent_data]),
                np.mean([d.soil_moisture for d in recent_data]),
                np.mean([d.soil_ph for d in recent_data]),
                np.sum([d.rainfall for d in recent_data]),
                np.mean([d.ndvi for d in recent_data]),
                field.area_hectares,
            ]
            
            # Pad to 30 features
            features += [0] * (30 - len(features))
        else:
            features = [0] * 30
        
        features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            predicted_yield = self.yield_predictor(features_tensor)
        
        yield_per_hectare = predicted_yield.item() * 10  # Scale up
        total_yield = yield_per_hectare * field.area_hectares
        
        return {
            'field_id': field_id,
            'predicted_yield_tonnes': total_yield,
            'yield_per_hectare': yield_per_hectare,
            'confidence_interval': (total_yield * 0.9, total_yield * 1.1),
            'expected_revenue': total_yield * 200,  # $200 per tonne
            'harvest_date_estimate': datetime.now().strftime('%Y-%m-%d')
        }
    
    def comprehensive_analysis(self, field_id: str, growth_stage: float = 0.5) -> Dict:
        """Complete field analysis"""
        logger.info(f"Performing comprehensive analysis for field {field_id}")
        
        # Get latest sensor data
        sensor_data = self.sensor_history[field_id][-1] if self.sensor_history[field_id] else SensorData(
            datetime.now(), 25.0, 60.0, 0.65, 6.5, 0.0, 0.75
        )
        
        # Crop health analysis
        health_report = self.analyze_crop_health(field_id)
        
        # Disease detection
        disease_report = self.detect_diseases(field_id)
        
        # Yield prediction
        yield_forecast = self.predict_yield(field_id)
        
        # Irrigation optimization
        irrigation_plan = self.irrigation_optimizer.optimize_irrigation(
            self.fields[field_id], sensor_data, growth_stage
        )
        
        # Weather risk assessment
        weather_risk = self.weather_forecaster.assess_risk(7)
        
        return {
            'field_id': field_id,
            'analysis_timestamp': datetime.now(),
            'crop_health': health_report,
            'disease_detection': disease_report,
            'yield_forecast': yield_forecast,
            'irrigation_plan': irrigation_plan,
            'weather_risk': weather_risk,
            'overall_status': self._determine_overall_status(health_report, disease_report, weather_risk)
        }
    
    def _determine_overall_status(self, health, disease, weather) -> str:
        """Determine overall field status"""
        if health['health_status'] == 'critical' or disease['requires_treatment']:
            return 'critical'
        elif health['health_status'] == 'diseased' or weather['risk_level'] == 'high':
            return 'warning'
        else:
            return 'normal'


def main():
    """Main execution"""
    # Initialize system
    system = SmartAgricultureSystem()
    
    # Register field
    field = Field(
        field_id="FIELD_001",
        location=(40.7128, -74.0060),
        area_hectares=50.0,
        crop_type="corn",
        soil_type="loam",
        irrigation_system="drip"
    )
    system.register_field(field)
    
    # Simulate sensor data
    for day in range(30):
        sensor_data = SensorData(
            timestamp=datetime.now(),
            temperature=25 + np.random.normal(0, 3),
            humidity=60 + np.random.normal(0, 10),
            soil_moisture=0.65 + np.random.normal(0, 0.1),
            soil_ph=6.5 + np.random.normal(0, 0.2),
            rainfall=np.random.exponential(2),
            ndvi=0.75 + np.random.normal(0, 0.05)
        )
        system.record_sensor_data("FIELD_001", sensor_data)
    
    # Perform comprehensive analysis
    analysis = system.comprehensive_analysis("FIELD_001", growth_stage=0.6)
    
    # Display results
    print("\n" + "="*70)
    print("SMART AGRICULTURE MONITORING REPORT")
    print("="*70)
    print(f"\nField ID: {analysis['field_id']}")
    print(f"Analysis Time: {analysis['analysis_timestamp']}")
    print(f"Overall Status: {analysis['overall_status'].upper()}")
    
    print("\n🌱 Crop Health:")
    health = analysis['crop_health']
    print(f"  Status: {health['health_status'].upper()}")
    print(f"  Confidence: {health['confidence']:.2%}")
    print("  Health Scores:")
    for status, score in health['health_scores'].items():
        print(f"    {status}: {score:.2%}")
    
    print("\n🦠 Disease Detection:")
    diseases = analysis['disease_detection']
    if diseases['diseases_detected']:
        for disease in diseases['diseases_detected']:
            print(f"  • {disease['disease']} (Probability: {disease['probability']:.2%})")
            print(f"    Treatment: {disease['treatment']}")
    else:
        print("  No diseases detected")
    
    print("\n📊 Yield Forecast:")
    yield_data = analysis['yield_forecast']
    print(f"  Total Yield: {yield_data['predicted_yield_tonnes']:.2f} tonnes")
    print(f"  Per Hectare: {yield_data['yield_per_hectare']:.2f} tonnes/ha")
    print(f"  Expected Revenue: ${yield_data['expected_revenue']:.2f}")
    
    print("\n💧 Irrigation Recommendation:")
    irrigation = analysis['irrigation_plan']
    print(f"  Urgency: {irrigation['urgency'].upper()}")
    print(f"  Water Needed: {irrigation['irrigation_needed_mm']:.1f} mm")
    print(f"  Volume: {irrigation['water_volume_m3']:.1f} m³")
    print(f"  Schedule In: {irrigation['schedule_in_hours']} hours")
    print(f"  Duration: {irrigation['duration_hours']:.1f} hours")
    print(f"  Estimated Cost: ${irrigation['cost_estimate']:.2f}")
    
    print("\n🌤️ Weather Risk Assessment:")
    weather = analysis['weather_risk']
    print(f"  Risk Level: {weather['risk_level'].upper()}")
    print(f"  Heavy Rain Days: {weather['heavy_rain_days']}")
    print(f"  Frost Risk Days: {weather['frost_risk_days']}")
    print(f"  Heat Stress Days: {weather['heat_stress_days']}")
    if weather['recommendations']:
        print("  Recommendations:")
        for rec in weather['recommendations']:
            print(f"    • {rec}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
