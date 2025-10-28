"""Autonomous Quality Control Inspector - Computer vision for defect detection"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List
from dataclasses import dataclass
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)

class DefectType(Enum):
    NONE = "none"
    SCRATCH = "scratch"
    CRACK = "crack"
    DENT = "dent"
    DISCOLORATION = "discoloration"

@dataclass
class Product:
    product_id: str
    image: np.ndarray
    production_line: str

class DefectDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 5)
        )
    
    def forward(self, x):
        return self.cnn(x)

class QualityControlSystem:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = DefectDetector().to(device)
        self.defect_types = list(DefectType)
    
    def inspect_product(self, product: Product) -> Dict:
        image_tensor = torch.FloatTensor(product.image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(image_tensor)
            probs = torch.softmax(logits, dim=-1)
            defect_id = torch.argmax(probs).item()
        
        defect_type = self.defect_types[defect_id].value
        confidence = probs[0, defect_id].item()
        
        quality_score = 1.0 if defect_type == 'none' else 1.0 - confidence
        decision = 'pass' if quality_score > 0.9 else 'reject'
        
        return {'product_id': product.product_id, 'defect_type': defect_type, 
                'confidence': confidence, 'quality_score': quality_score, 'decision': decision}

def main():
    system = QualityControlSystem()
    products = [Product(f"PROD_{i:03d}", np.random.rand(3, 224, 224), "Line_A") for i in range(5)]
    
    print("\nAUTONOMOUS QUALITY CONTROL")
    passed = 0
    for product in products:
        result = system.inspect_product(product)
        print(f"\n{result['product_id']}: {result['decision'].upper()}")
        print(f"  Defect: {result['defect_type']}, Score: {result['quality_score']:.2%}")
        if result['decision'] == 'pass':
            passed += 1
    
    print(f"\nPass Rate: {passed/len(products):.2%}")

if __name__ == "__main__":
    main()
