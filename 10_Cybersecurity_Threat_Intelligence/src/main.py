"""
Cybersecurity Threat Intelligence System
AI-powered threat detection, vulnerability assessment, and automated incident response
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ThreatLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class SecurityEvent:
    event_id: str
    timestamp: datetime
    source_ip: str
    dest_ip: str
    event_type: str
    payload_size: int
    protocol: str


class AnomalyDetector(nn.Module):
    """LSTM-based network anomaly detection"""
    
    def __init__(self, input_dim: int = 20):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, 128, 2, batch_first=True, dropout=0.2)
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        return self.classifier(lstm_out[:, -1, :])


class CybersecuritySystem:
    """Main cybersecurity threat intelligence system"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = AnomalyDetector().to(device)
        self.threat_patterns = self._load_threat_patterns()
        
    def _load_threat_patterns(self) -> Dict:
        return {
            'port_scan': {'pattern': 'sequential_ports', 'severity': 'high'},
            'ddos': {'pattern': 'high_volume', 'severity': 'critical'},
            'sql_injection': {'pattern': 'sql_keywords', 'severity': 'critical'},
            'malware': {'pattern': 'suspicious_payload', 'severity': 'critical'}
        }
    
    def analyze_event(self, event: SecurityEvent) -> Dict:
        """Analyze security event"""
        # Prepare features
        features = np.array([
            hash(event.source_ip) % 1000,
            hash(event.dest_ip) % 1000,
            event.payload_size / 1000,
            hash(event.protocol) % 100
        ] + [0] * 16)
        
        features_tensor = torch.FloatTensor(features).unsqueeze(0).unsqueeze(0).to(self.device)
        
        # Detect anomaly
        with torch.no_grad():
            logits = self.model(features_tensor)
            probs = torch.softmax(logits, dim=-1)
            is_threat = probs[0, 1].item() > 0.7
        
        # Classify threat type
        threat_type = self._classify_threat(event)
        threat_level = self._assess_threat_level(is_threat, threat_type)
        
        return {
            'event_id': event.event_id,
            'is_threat': is_threat,
            'threat_probability': probs[0, 1].item(),
            'threat_type': threat_type,
            'threat_level': threat_level.value,
            'recommended_action': self._recommend_action(threat_level),
            'timestamp': datetime.now()
        }
    
    def _classify_threat(self, event: SecurityEvent) -> str:
        """Classify type of threat"""
        if event.payload_size > 10000:
            return 'ddos'
        elif 'sql' in event.event_type.lower():
            return 'sql_injection'
        elif event.event_type == 'scan':
            return 'port_scan'
        else:
            return 'unknown'
    
    def _assess_threat_level(self, is_threat: bool, threat_type: str) -> ThreatLevel:
        """Assess threat severity"""
        if not is_threat:
            return ThreatLevel.LOW
        
        severity_map = {
            'ddos': ThreatLevel.CRITICAL,
            'sql_injection': ThreatLevel.CRITICAL,
            'port_scan': ThreatLevel.HIGH,
            'unknown': ThreatLevel.MEDIUM
        }
        
        return severity_map.get(threat_type, ThreatLevel.MEDIUM)
    
    def _recommend_action(self, threat_level: ThreatLevel) -> str:
        """Recommend response action"""
        actions = {
            ThreatLevel.CRITICAL: "Immediate isolation and incident response",
            ThreatLevel.HIGH: "Block source and investigate",
            ThreatLevel.MEDIUM: "Monitor and log activity",
            ThreatLevel.LOW: "Continue monitoring"
        }
        return actions[threat_level]


def main():
    """Main execution"""
    system = CybersecuritySystem()
    
    # Sample events
    events = [
        SecurityEvent("E001", datetime.now(), "192.168.1.100", "10.0.0.50", 
                     "scan", 500, "TCP"),
        SecurityEvent("E002", datetime.now(), "203.0.113.45", "10.0.0.50",
                     "sql_query", 2000, "HTTP"),
        SecurityEvent("E003", datetime.now(), "198.51.100.1", "10.0.0.50",
                     "traffic", 50000, "UDP")
    ]
    
    print("\n" + "="*70)
    print("CYBERSECURITY THREAT ANALYSIS")
    print("="*70)
    
    for event in events:
        result = system.analyze_event(event)
        print(f"\nEvent ID: {result['event_id']}")
        print(f"Threat Detected: {result['is_threat']}")
        print(f"Probability: {result['threat_probability']:.2%}")
        print(f"Type: {result['threat_type']}")
        print(f"Level: {result['threat_level'].upper()}")
        print(f"Action: {result['recommended_action']}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
