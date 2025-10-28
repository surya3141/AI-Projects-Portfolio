"""
Financial Fraud Detection Engine
Real-time transaction monitoring with anomaly detection and graph neural networks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Transaction:
    """Transaction data structure"""
    transaction_id: str
    timestamp: datetime
    amount: float
    sender_id: str
    receiver_id: str
    transaction_type: str
    location: Tuple[float, float]
    merchant_category: str
    is_online: bool
    device_id: str


class GraphAttentionLayer(nn.Module):
    """Graph Attention Network layer"""
    
    def __init__(self, in_features: int, out_features: int, dropout: float = 0.6, alpha: float = 0.2):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha
        
        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        
        self.a = nn.Parameter(torch.zeros(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        
        self.leakyrelu = nn.LeakyReLU(self.alpha)
        
    def forward(self, input: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = torch.mm(input, self.W)
        N = h.size()[0]
        
        # Attention mechanism
        a_input = torch.cat([h.repeat(1, N).view(N * N, -1), h.repeat(N, 1)], dim=1).view(N, -1, 2 * self.out_features)
        e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(2))
        
        # Masked attention
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = F.dropout(attention, self.dropout, training=self.training)
        
        h_prime = torch.matmul(attention, h)
        return F.elu(h_prime)


class TransactionEncoder(nn.Module):
    """Encode transaction features"""
    
    def __init__(self, input_dim: int = 50, hidden_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class GraphNeuralNetwork(nn.Module):
    """GNN for transaction graph analysis"""
    
    def __init__(self, input_dim: int = 128, hidden_dim: int = 256, num_layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([
            GraphAttentionLayer(input_dim if i == 0 else hidden_dim, hidden_dim)
            for i in range(num_layers)
        ])
        
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )
        
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, adj)
        
        # Graph-level readout
        graph_embedding = torch.mean(x, dim=0, keepdim=True)
        return self.readout(graph_embedding)


class TemporalAttentionRNN(nn.Module):
    """RNN with temporal attention for sequence analysis"""
    
    def __init__(self, input_dim: int = 128, hidden_dim: int = 256):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.3)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 64)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        attended, _ = self.attention(lstm_out, lstm_out, lstm_out)
        last_output = attended[:, -1, :]
        return self.fc(last_output)


class AnomalyDetector(nn.Module):
    """Multi-modal fraud detection model"""
    
    def __init__(self, feature_dim: int = 50):
        super().__init__()
        self.transaction_encoder = TransactionEncoder(feature_dim)
        self.gnn = GraphNeuralNetwork()
        self.temporal_rnn = TemporalAttentionRNN()
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(64 + 64, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)  # Binary classification: fraud or legitimate
        )
        
        # Autoencoder for reconstruction-based anomaly detection
        self.autoencoder = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim)
        )
        
    def forward(self, transaction_features: torch.Tensor,
                graph_features: torch.Tensor,
                adj_matrix: torch.Tensor,
                sequence_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Encode transaction
        encoded = self.transaction_encoder(transaction_features)
        
        # Graph analysis
        graph_repr = self.gnn(graph_features, adj_matrix)
        
        # Temporal analysis
        temporal_repr = self.temporal_rnn(sequence_features)
        
        # Fuse representations
        combined = torch.cat([graph_repr, temporal_repr], dim=-1)
        fraud_logits = self.fusion(combined)
        
        # Reconstruction for anomaly score
        reconstructed = self.autoencoder(transaction_features)
        
        return fraud_logits, reconstructed


class FeatureExtractor:
    """Extract features from transactions"""
    
    @staticmethod
    def extract_transaction_features(transaction: Transaction,
                                    user_history: List[Transaction]) -> np.ndarray:
        """Extract features from a single transaction"""
        features = []
        
        # Transaction amount features
        features.append(np.log1p(transaction.amount))
        
        if user_history:
            recent_amounts = [t.amount for t in user_history[-10:]]
            features.append(transaction.amount / (np.mean(recent_amounts) + 1e-6))
            features.append(transaction.amount / (np.std(recent_amounts) + 1e-6))
        else:
            features.extend([0, 0])
        
        # Time features
        features.append(transaction.timestamp.hour / 24.0)
        features.append(transaction.timestamp.weekday() / 7.0)
        features.append(transaction.timestamp.day / 31.0)
        
        # Location features
        features.extend(transaction.location)
        
        # Categorical features (one-hot encoded)
        transaction_types = ['transfer', 'payment', 'withdrawal', 'deposit']
        features.extend([1 if transaction.transaction_type == t else 0 for t in transaction_types])
        
        # Device and online features
        features.append(1 if transaction.is_online else 0)
        
        # User behavior features
        if user_history:
            # Transaction frequency
            time_diffs = [(transaction.timestamp - t.timestamp).total_seconds() / 3600 
                         for t in user_history[-5:]]
            features.append(np.mean(time_diffs) if time_diffs else 0)
            
            # Location changes
            location_changes = [
                np.sqrt((transaction.location[0] - t.location[0])**2 + 
                       (transaction.location[1] - t.location[1])**2)
                for t in user_history[-3:]
            ]
            features.append(np.mean(location_changes) if location_changes else 0)
        else:
            features.extend([0, 0])
        
        # Pad to fixed size
        while len(features) < 50:
            features.append(0)
        
        return np.array(features[:50])
    
    @staticmethod
    def build_transaction_graph(transactions: List[Transaction]) -> Tuple[np.ndarray, List[str]]:
        """Build graph representation of transactions"""
        # Create node list (unique users)
        users = set()
        for t in transactions:
            users.add(t.sender_id)
            users.add(t.receiver_id)
        
        user_list = list(users)
        user_to_idx = {user: idx for idx, user in enumerate(user_list)}
        
        # Create adjacency matrix
        n = len(user_list)
        adj_matrix = np.zeros((n, n))
        
        for t in transactions:
            sender_idx = user_to_idx[t.sender_id]
            receiver_idx = user_to_idx[t.receiver_id]
            adj_matrix[sender_idx][receiver_idx] += 1
            adj_matrix[receiver_idx][sender_idx] += 1  # Undirected
        
        return adj_matrix, user_list


class RiskScorer:
    """Calculate risk scores using multiple methods"""
    
    @staticmethod
    def calculate_velocity_score(transaction: Transaction, 
                                 recent_transactions: List[Transaction]) -> float:
        """Calculate velocity-based risk score"""
        if not recent_transactions:
            return 0.0
        
        # Check transaction frequency
        time_window = 3600  # 1 hour
        recent_in_window = [
            t for t in recent_transactions
            if (transaction.timestamp - t.timestamp).total_seconds() < time_window
        ]
        
        if len(recent_in_window) > 5:
            return 0.8
        
        # Check amount velocity
        total_amount = sum(t.amount for t in recent_in_window)
        if total_amount > 10000:
            return 0.7
        
        return 0.2
    
    @staticmethod
    def calculate_location_risk(transaction: Transaction,
                               user_history: List[Transaction]) -> float:
        """Calculate location-based risk"""
        if not user_history:
            return 0.3
        
        recent_location = user_history[-1].location
        distance = np.sqrt(
            (transaction.location[0] - recent_location[0])**2 +
            (transaction.location[1] - recent_location[1])**2
        )
        
        # Suspicious if location changed significantly in short time
        time_diff = (transaction.timestamp - user_history[-1].timestamp).total_seconds()
        if time_diff < 3600 and distance > 100:  # 100km in 1 hour
            return 0.9
        
        return min(distance / 1000, 1.0)  # Normalize
    
    @staticmethod
    def calculate_amount_risk(transaction: Transaction,
                             user_history: List[Transaction]) -> float:
        """Calculate amount-based risk"""
        if not user_history:
            return 0.5
        
        amounts = [t.amount for t in user_history]
        mean_amount = np.mean(amounts)
        std_amount = np.std(amounts)
        
        if std_amount == 0:
            return 0.3
        
        z_score = abs((transaction.amount - mean_amount) / std_amount)
        return min(z_score / 5, 1.0)


class FraudDetectionSystem:
    """Main fraud detection system"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        logger.info(f"Initializing Fraud Detection System on {device}")
        
        self.model = AnomalyDetector().to(device)
        self.feature_extractor = FeatureExtractor()
        self.risk_scorer = RiskScorer()
        
        # Transaction history
        self.transaction_history: Dict[str, List[Transaction]] = defaultdict(list)
        self.all_transactions: List[Transaction] = []
        
        # Thresholds
        self.fraud_threshold = 0.7
        self.reconstruction_threshold = 0.5
        
    def preprocess_transaction(self, transaction: Transaction) -> Dict[str, torch.Tensor]:
        """Preprocess transaction for model input"""
        user_history = self.transaction_history.get(transaction.sender_id, [])
        
        # Extract features
        features = self.feature_extractor.extract_transaction_features(
            transaction, user_history
        )
        
        # Build graph (using recent transactions)
        recent_transactions = self.all_transactions[-100:] if self.all_transactions else []
        adj_matrix, _ = self.feature_extractor.build_transaction_graph(
            recent_transactions + [transaction]
        )
        
        # Create sequence features (last 10 transactions of user)
        sequence = user_history[-10:] if len(user_history) >= 10 else user_history
        sequence_features = np.array([
            self.feature_extractor.extract_transaction_features(t, user_history[:i])
            for i, t in enumerate(sequence)
        ])
        
        if len(sequence_features) < 10:
            padding = np.zeros((10 - len(sequence_features), 50))
            sequence_features = np.vstack([padding, sequence_features])
        
        # Convert to tensors
        return {
            'transaction_features': torch.FloatTensor(features).unsqueeze(0).to(self.device),
            'graph_features': torch.FloatTensor(
                np.random.randn(adj_matrix.shape[0], 128)
            ).to(self.device),
            'adj_matrix': torch.FloatTensor(adj_matrix).to(self.device),
            'sequence_features': torch.FloatTensor(sequence_features).unsqueeze(0).to(self.device)
        }
    
    def detect_fraud(self, transaction: Transaction) -> Dict:
        """Detect if transaction is fraudulent"""
        logger.info(f"Analyzing transaction {transaction.transaction_id}")
        
        # Preprocess
        inputs = self.preprocess_transaction(transaction)
        
        # Model prediction
        with torch.no_grad():
            fraud_logits, reconstructed = self.model(
                inputs['transaction_features'],
                inputs['graph_features'],
                inputs['adj_matrix'],
                inputs['sequence_features']
            )
            
            fraud_probs = torch.softmax(fraud_logits, dim=-1)
            fraud_score = fraud_probs[0, 1].item()
            
            # Reconstruction error
            reconstruction_error = F.mse_loss(
                reconstructed,
                inputs['transaction_features']
            ).item()
        
        # Rule-based risk scores
        user_history = self.transaction_history.get(transaction.sender_id, [])
        velocity_risk = self.risk_scorer.calculate_velocity_score(transaction, user_history)
        location_risk = self.risk_scorer.calculate_location_risk(transaction, user_history)
        amount_risk = self.risk_scorer.calculate_amount_risk(transaction, user_history)
        
        # Combined risk score
        combined_risk = (
            0.5 * fraud_score +
            0.2 * velocity_risk +
            0.15 * location_risk +
            0.15 * amount_risk
        )
        
        is_fraud = combined_risk > self.fraud_threshold
        
        # Update history
        self.transaction_history[transaction.sender_id].append(transaction)
        self.all_transactions.append(transaction)
        
        return {
            'transaction_id': transaction.transaction_id,
            'is_fraud': is_fraud,
            'fraud_score': combined_risk,
            'ml_score': fraud_score,
            'reconstruction_error': reconstruction_error,
            'risk_factors': {
                'velocity_risk': velocity_risk,
                'location_risk': location_risk,
                'amount_risk': amount_risk
            },
            'timestamp': transaction.timestamp,
            'action': 'BLOCK' if is_fraud else 'APPROVE',
            'confidence': max(combined_risk, 1 - combined_risk)
        }
    
    def batch_detect(self, transactions: List[Transaction]) -> List[Dict]:
        """Detect fraud in multiple transactions"""
        results = []
        for transaction in transactions:
            result = self.detect_fraud(transaction)
            results.append(result)
        return results


def main():
    """Main execution"""
    # Initialize system
    fraud_detector = FraudDetectionSystem()
    
    # Create sample transactions
    transactions = [
        Transaction(
            "T001", datetime.now(), 150.0, "U001", "M001",
            "payment", (40.7128, -74.0060), "retail", False, "D001"
        ),
        Transaction(
            "T002", datetime.now(), 5000.0, "U001", "M002",
            "transfer", (40.7580, -73.9855), "banking", True, "D001"
        ),
        Transaction(
            "T003", datetime.now(), 10000.0, "U001", "M003",
            "withdrawal", (51.5074, -0.1278), "banking", True, "D002"
        )
    ]
    
    # Detect fraud
    results = fraud_detector.batch_detect(transactions)
    
    # Display results
    print("\n" + "="*70)
    print("FRAUD DETECTION RESULTS")
    print("="*70)
    
    for result in results:
        print(f"\nTransaction ID: {result['transaction_id']}")
        print(f"Action: {result['action']}")
        print(f"Fraud Score: {result['fraud_score']:.2%}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"ML Score: {result['ml_score']:.2%}")
        print(f"Reconstruction Error: {result['reconstruction_error']:.4f}")
        print("Risk Factors:")
        for factor, score in result['risk_factors'].items():
            print(f"  {factor}: {score:.2%}")
        print("-" * 70)
    
    print("="*70)


if __name__ == "__main__":
    main()
