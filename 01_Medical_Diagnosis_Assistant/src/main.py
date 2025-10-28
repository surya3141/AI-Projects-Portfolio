"""
AI-Powered Medical Diagnosis Assistant
Multi-modal AI system for analyzing medical images, symptoms, and patient history
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PatientData:
    """Patient information container"""
    patient_id: str
    age: int
    gender: str
    symptoms: List[str]
    medical_history: List[str]
    lab_results: Dict[str, float]
    image_path: Optional[str] = None
    timestamp: datetime = datetime.now()


class MedicalImageEncoder(nn.Module):
    """CNN-based medical image encoder"""
    
    def __init__(self, embedding_dim: int = 512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        
        self.projection = nn.Linear(512, embedding_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        features = features.view(features.size(0), -1)
        return self.projection(features)


class SymptomEncoder(nn.Module):
    """Transformer-based symptom encoder"""
    
    def __init__(self, vocab_size: int = 5000, embedding_dim: int = 512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=8,
                dim_feedforward=2048,
                dropout=0.1,
                batch_first=True
            ),
            num_layers=4
        )
        self.pooling = nn.AdaptiveAvgPool1d(1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        transformed = self.transformer(embedded)
        pooled = self.pooling(transformed.transpose(1, 2)).squeeze(-1)
        return pooled


class MultiModalFusion(nn.Module):
    """Fusion module for multi-modal inputs"""
    
    def __init__(self, embedding_dim: int = 512):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, 2048),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(2048, embedding_dim)
        )
        
    def forward(self, image_features: torch.Tensor, 
                symptom_features: torch.Tensor,
                lab_features: torch.Tensor) -> torch.Tensor:
        # Stack features
        features = torch.stack([image_features, symptom_features, lab_features], dim=1)
        
        # Self-attention
        attended, _ = self.attention(features, features, features)
        attended = self.layer_norm(attended + features)
        
        # Feed forward
        output = self.feed_forward(attended)
        output = self.layer_norm(output + attended)
        
        # Global pooling
        return output.mean(dim=1)


class DiagnosisClassifier(nn.Module):
    """Final diagnosis classification head"""
    
    def __init__(self, embedding_dim: int = 512, num_diseases: int = 100):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_diseases)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


class ExplainableAI:
    """Generate explanations for diagnosis predictions"""
    
    @staticmethod
    def generate_attention_map(model: nn.Module, 
                              input_data: torch.Tensor) -> np.ndarray:
        """Generate attention visualization"""
        # Grad-CAM implementation
        model.eval()
        gradients = []
        activations = []
        
        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0])
            
        def forward_hook(module, input, output):
            activations.append(output)
        
        # Register hooks
        handle_backward = model.register_full_backward_hook(backward_hook)
        handle_forward = model.register_forward_hook(forward_hook)
        
        # Forward and backward pass
        output = model(input_data)
        output.backward(torch.ones_like(output))
        
        # Remove hooks
        handle_backward.remove()
        handle_forward.remove()
        
        # Compute attention map
        if gradients and activations:
            weights = torch.mean(gradients[0], dim=(2, 3), keepdim=True)
            attention = torch.sum(weights * activations[0], dim=1).squeeze()
            attention = torch.relu(attention)
            return attention.detach().cpu().numpy()
        
        return np.zeros((7, 7))
    
    @staticmethod
    def feature_importance(features: Dict[str, float], 
                          weights: np.ndarray) -> List[Tuple[str, float]]:
        """Calculate feature importance scores"""
        importance_scores = []
        feature_list = list(features.keys())
        
        for i, feature_name in enumerate(feature_list):
            if i < len(weights):
                score = abs(weights[i]) * features[feature_name]
                importance_scores.append((feature_name, score))
        
        return sorted(importance_scores, key=lambda x: x[1], reverse=True)


class MedicalDiagnosisSystem:
    """Main diagnosis system orchestrator"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        logger.info(f"Initializing Medical Diagnosis System on {device}")
        
        # Initialize models
        self.image_encoder = MedicalImageEncoder().to(device)
        self.symptom_encoder = SymptomEncoder().to(device)
        self.fusion_module = MultiModalFusion().to(device)
        self.classifier = DiagnosisClassifier().to(device)
        self.explainer = ExplainableAI()
        
        # Disease database
        self.disease_database = self._load_disease_database()
        
    def _load_disease_database(self) -> Dict[int, Dict]:
        """Load disease information database"""
        # Simulated disease database
        return {
            0: {"name": "Pneumonia", "severity": "high", "treatment": "Antibiotics, Rest"},
            1: {"name": "COVID-19", "severity": "high", "treatment": "Antiviral, Supportive care"},
            2: {"name": "Influenza", "severity": "medium", "treatment": "Antiviral, Fluids"},
            3: {"name": "Tuberculosis", "severity": "high", "treatment": "Multi-drug therapy"},
            4: {"name": "Asthma", "severity": "medium", "treatment": "Bronchodilators, Steroids"},
            # ... more diseases
        }
    
    def preprocess_patient_data(self, patient: PatientData) -> Dict[str, torch.Tensor]:
        """Preprocess patient data for model input"""
        # Image preprocessing (simulated)
        if patient.image_path:
            image_tensor = torch.randn(1, 3, 224, 224).to(self.device)
        else:
            image_tensor = torch.zeros(1, 3, 224, 224).to(self.device)
        
        # Symptom encoding (simulated)
        symptom_tensor = torch.randint(0, 5000, (1, 50)).to(self.device)
        
        # Lab results encoding
        lab_values = list(patient.lab_results.values())
        lab_tensor = torch.tensor([lab_values[:512] + [0] * (512 - len(lab_values))]).float().to(self.device)
        
        return {
            'image': image_tensor,
            'symptoms': symptom_tensor,
            'lab_results': lab_tensor
        }
    
    def diagnose(self, patient: PatientData) -> Dict:
        """Perform diagnosis on patient data"""
        logger.info(f"Analyzing patient {patient.patient_id}")
        
        # Preprocess data
        inputs = self.preprocess_patient_data(patient)
        
        # Encode modalities
        with torch.no_grad():
            image_features = self.image_encoder(inputs['image'])
            symptom_features = self.symptom_encoder(inputs['symptoms'])
            lab_features = inputs['lab_results']
            
            # Fuse features
            fused_features = self.fusion_module(
                image_features, 
                symptom_features, 
                lab_features
            )
            
            # Classify
            logits = self.classifier(fused_features)
            probabilities = torch.softmax(logits, dim=-1)
            
            # Get top predictions
            top_k = 5
            top_probs, top_indices = torch.topk(probabilities, top_k)
        
        # Generate explanations
        attention_map = self.explainer.generate_attention_map(
            self.image_encoder, 
            inputs['image']
        )
        
        feature_importance = self.explainer.feature_importance(
            patient.lab_results,
            fused_features.cpu().numpy()[0]
        )
        
        # Prepare results
        diagnoses = []
        for prob, idx in zip(top_probs[0], top_indices[0]):
            disease_id = idx.item()
            if disease_id in self.disease_database:
                disease_info = self.disease_database[disease_id]
                diagnoses.append({
                    'disease': disease_info['name'],
                    'confidence': prob.item(),
                    'severity': disease_info['severity'],
                    'recommended_treatment': disease_info['treatment']
                })
        
        return {
            'patient_id': patient.patient_id,
            'timestamp': patient.timestamp,
            'diagnoses': diagnoses,
            'attention_visualization': attention_map,
            'important_features': feature_importance[:10],
            'recommendation': self._generate_recommendation(diagnoses[0])
        }
    
    def _generate_recommendation(self, primary_diagnosis: Dict) -> str:
        """Generate clinical recommendation"""
        severity = primary_diagnosis['severity']
        disease = primary_diagnosis['disease']
        confidence = primary_diagnosis['confidence']
        
        if confidence < 0.5:
            return "Low confidence. Recommend additional tests and specialist consultation."
        elif severity == 'high':
            return f"Immediate attention required for {disease}. Begin treatment protocol immediately."
        else:
            return f"Monitor patient. Consider outpatient treatment for {disease}."
    
    def batch_diagnose(self, patients: List[PatientData]) -> List[Dict]:
        """Process multiple patients"""
        results = []
        for patient in patients:
            try:
                result = self.diagnose(patient)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing patient {patient.patient_id}: {str(e)}")
                results.append({'error': str(e), 'patient_id': patient.patient_id})
        
        return results


def main():
    """Main execution function"""
    # Initialize system
    diagnosis_system = MedicalDiagnosisSystem()
    
    # Create sample patient
    patient = PatientData(
        patient_id="P001",
        age=45,
        gender="M",
        symptoms=["cough", "fever", "shortness_of_breath"],
        medical_history=["hypertension", "diabetes"],
        lab_results={
            "white_blood_cell_count": 12000,
            "c_reactive_protein": 85.5,
            "oxygen_saturation": 92.0,
            "temperature": 101.5
        },
        image_path="chest_xray.jpg"
    )
    
    # Perform diagnosis
    result = diagnosis_system.diagnose(patient)
    
    # Display results
    print("\n" + "="*60)
    print("MEDICAL DIAGNOSIS REPORT")
    print("="*60)
    print(f"Patient ID: {result['patient_id']}")
    print(f"Timestamp: {result['timestamp']}")
    print("\nTop Diagnoses:")
    for i, diag in enumerate(result['diagnoses'], 1):
        print(f"\n{i}. {diag['disease']}")
        print(f"   Confidence: {diag['confidence']:.2%}")
        print(f"   Severity: {diag['severity']}")
        print(f"   Treatment: {diag['recommended_treatment']}")
    
    print(f"\nRecommendation: {result['recommendation']}")
    print("\nTop Important Features:")
    for feature, importance in result['important_features']:
        print(f"  - {feature}: {importance:.4f}")
    print("="*60)


if __name__ == "__main__":
    main()
