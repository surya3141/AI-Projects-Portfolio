"""
Personalized Learning Platform
Adaptive AI tutor with knowledge graph, performance prediction, and content recommendation
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Student:
    student_id: str
    name: str
    grade_level: int
    learning_style: str  # visual, auditory, kinesthetic, reading
    strengths: List[str]
    weaknesses: List[str]


@dataclass
class LearningContent:
    content_id: str
    title: str
    subject: str
    difficulty: float  # 0-1
    prerequisites: List[str]
    concepts: List[str]
    content_type: str  # video, text, interactive, quiz


@dataclass
class StudentInteraction:
    student_id: str
    content_id: str
    timestamp: datetime
    time_spent: float
    score: Optional[float]
    completed: bool


class KnowledgeGraphEmbedding(nn.Module):
    """Knowledge graph embedding for concept relationships"""
    
    def __init__(self, num_concepts: int, embedding_dim: int = 128):
        super().__init__()
        self.concept_embeddings = nn.Embedding(num_concepts, embedding_dim)
        self.relation_embeddings = nn.Embedding(10, embedding_dim)  # Different relation types
        
    def forward(self, head: torch.Tensor, relation: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
        head_emb = self.concept_embeddings(head)
        rel_emb = self.relation_embeddings(relation)
        tail_emb = self.concept_embeddings(tail)
        
        # TransE scoring function
        score = head_emb + rel_emb - tail_emb
        return torch.norm(score, p=2, dim=-1)


class StudentModelingNetwork(nn.Module):
    """Model student knowledge state"""
    
    def __init__(self, input_dim: int = 64, hidden_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        self.knowledge_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64)  # Knowledge state vector
        )
        
        self.performance_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward(self, student_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(student_features)
        knowledge_state = self.knowledge_predictor(encoded)
        performance = self.performance_predictor(encoded)
        return knowledge_state, performance


class ContentRecommender(nn.Module):
    """Recommend learning content based on student state"""
    
    def __init__(self, student_dim: int = 64, content_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.student_encoder = nn.Linear(student_dim, hidden_dim)
        self.content_encoder = nn.Linear(content_dim, hidden_dim)
        
        self.interaction_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward(self, student_emb: torch.Tensor, content_emb: torch.Tensor) -> torch.Tensor:
        student_enc = self.student_encoder(student_emb)
        content_enc = self.content_encoder(content_emb)
        
        combined = torch.cat([student_enc, content_enc], dim=-1)
        suitability = self.interaction_net(combined)
        return suitability


class AdaptiveDifficultyController:
    """Dynamically adjust content difficulty"""
    
    def __init__(self, target_success_rate: float = 0.75):
        self.target_success_rate = target_success_rate
        self.alpha = 0.1  # Learning rate for adjustment
        
    def calculate_optimal_difficulty(self, 
                                    student_performance: List[float],
                                    current_difficulty: float) -> float:
        """Calculate optimal difficulty level"""
        if not student_performance:
            return current_difficulty
        
        recent_performance = np.mean(student_performance[-10:])
        
        # Adjust difficulty based on performance
        if recent_performance > self.target_success_rate + 0.1:
            # Student doing too well, increase difficulty
            adjustment = self.alpha * (recent_performance - self.target_success_rate)
            new_difficulty = min(1.0, current_difficulty + adjustment)
        elif recent_performance < self.target_success_rate - 0.1:
            # Student struggling, decrease difficulty
            adjustment = self.alpha * (self.target_success_rate - recent_performance)
            new_difficulty = max(0.0, current_difficulty - adjustment)
        else:
            new_difficulty = current_difficulty
        
        return new_difficulty


class LearningPathOptimizer:
    """Optimize learning sequence using curriculum learning"""
    
    def __init__(self):
        self.concept_graph = {}  # Concept prerequisite graph
        
    def add_prerequisite(self, concept: str, prerequisite: str):
        """Add prerequisite relationship"""
        if concept not in self.concept_graph:
            self.concept_graph[concept] = []
        self.concept_graph[concept].append(prerequisite)
    
    def topological_sort(self, concepts: List[str]) -> List[str]:
        """Sort concepts in learning order"""
        in_degree = {c: 0 for c in concepts}
        
        for concept in concepts:
            if concept in self.concept_graph:
                for prereq in self.concept_graph[concept]:
                    if prereq in in_degree:
                        in_degree[concept] += 1
        
        queue = [c for c in concepts if in_degree[c] == 0]
        result = []
        
        while queue:
            current = queue.pop(0)
            result.append(current)
            
            # Reduce in-degree of dependent concepts
            for concept in concepts:
                if concept in self.concept_graph:
                    if current in self.concept_graph[concept]:
                        in_degree[concept] -= 1
                        if in_degree[concept] == 0:
                            queue.append(concept)
        
        return result
    
    def generate_learning_path(self, 
                              target_concepts: List[str],
                              mastered_concepts: List[str]) -> List[str]:
        """Generate optimal learning path"""
        # Find concepts to learn
        concepts_to_learn = [c for c in target_concepts if c not in mastered_concepts]
        
        # Sort by prerequisites
        ordered_concepts = self.topological_sort(concepts_to_learn)
        
        return ordered_concepts


class PersonalizedLearningSystem:
    """Main personalized learning system"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        logger.info(f"Initializing Personalized Learning System on {device}")
        
        # AI models
        self.knowledge_graph = KnowledgeGraphEmbedding(1000).to(device)
        self.student_model = StudentModelingNetwork().to(device)
        self.content_recommender = ContentRecommender().to(device)
        
        # Optimization components
        self.difficulty_controller = AdaptiveDifficultyController()
        self.path_optimizer = LearningPathOptimizer()
        
        # Data storage
        self.students: Dict[str, Student] = {}
        self.content_library: Dict[str, LearningContent] = {}
        self.interactions: Dict[str, List[StudentInteraction]] = defaultdict(list)
        self.student_knowledge: Dict[str, Dict[str, float]] = defaultdict(dict)
        
    def register_student(self, student: Student):
        """Register a new student"""
        self.students[student.student_id] = student
        logger.info(f"Registered student: {student.name}")
    
    def add_content(self, content: LearningContent):
        """Add learning content"""
        self.content_library[content.content_id] = content
        
        # Add prerequisites to learning path optimizer
        for prereq in content.prerequisites:
            for concept in content.concepts:
                self.path_optimizer.add_prerequisite(concept, prereq)
    
    def record_interaction(self, interaction: StudentInteraction):
        """Record student interaction"""
        self.interactions[interaction.student_id].append(interaction)
        
        # Update knowledge state if score available
        if interaction.score is not None:
            content = self.content_library[interaction.content_id]
            for concept in content.concepts:
                # Update knowledge estimate
                current_knowledge = self.student_knowledge[interaction.student_id].get(concept, 0.5)
                self.student_knowledge[interaction.student_id][concept] = (
                    0.7 * current_knowledge + 0.3 * interaction.score
                )
    
    def get_student_features(self, student_id: str) -> torch.Tensor:
        """Extract student features"""
        student = self.students[student_id]
        interactions = self.interactions[student_id]
        
        features = []
        
        # Performance metrics
        if interactions:
            scores = [i.score for i in interactions if i.score is not None]
            features.append(np.mean(scores) if scores else 0.5)
            features.append(np.std(scores) if len(scores) > 1 else 0.1)
            features.append(len([i for i in interactions if i.completed]) / len(interactions))
        else:
            features.extend([0.5, 0.1, 0.0])
        
        # Time engagement
        if interactions:
            avg_time = np.mean([i.time_spent for i in interactions])
            features.append(min(avg_time / 3600, 1.0))  # Normalize to hours
        else:
            features.append(0.0)
        
        # Learning style (one-hot)
        styles = ['visual', 'auditory', 'kinesthetic', 'reading']
        features.extend([1 if student.learning_style == s else 0 for s in styles])
        
        # Concept mastery
        mastered_count = sum(1 for k in self.student_knowledge[student_id].values() if k > 0.8)
        features.append(mastered_count / max(len(self.student_knowledge[student_id]), 1))
        
        # Pad to fixed size
        while len(features) < 64:
            features.append(0)
        
        return torch.FloatTensor(features[:64]).to(self.device)
    
    def predict_performance(self, student_id: str, content_id: str) -> float:
        """Predict student performance on content"""
        student_features = self.get_student_features(student_id).unsqueeze(0)
        
        with torch.no_grad():
            _, performance = self.student_model(student_features)
        
        return performance.item()
    
    def recommend_content(self, student_id: str, num_recommendations: int = 5) -> List[Tuple[str, float]]:
        """Recommend content for student"""
        student = self.students[student_id]
        student_features = self.get_student_features(student_id).unsqueeze(0)
        
        # Get student knowledge state
        with torch.no_grad():
            knowledge_state, _ = self.student_model(student_features)
        
        # Score all content
        recommendations = []
        for content_id, content in self.content_library.items():
            # Check prerequisites
            prerequisites_met = all(
                self.student_knowledge[student_id].get(prereq, 0) > 0.7
                for prereq in content.prerequisites
            )
            
            if not prerequisites_met:
                continue
            
            # Simulate content features
            content_features = torch.randn(1, 64).to(self.device)
            
            with torch.no_grad():
                suitability = self.content_recommender(knowledge_state, content_features)
            
            recommendations.append((content_id, suitability.item()))
        
        # Sort by suitability
        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:num_recommendations]
    
    def generate_personalized_curriculum(self, 
                                        student_id: str,
                                        target_concepts: List[str]) -> Dict:
        """Generate complete personalized curriculum"""
        student = self.students[student_id]
        
        # Get mastered concepts
        mastered = [
            concept for concept, knowledge in self.student_knowledge[student_id].items()
            if knowledge > 0.8
        ]
        
        # Generate learning path
        learning_path = self.path_optimizer.generate_learning_path(target_concepts, mastered)
        
        # Get current performance history
        interactions = self.interactions[student_id]
        recent_scores = [i.score for i in interactions[-20:] if i.score is not None]
        
        # Determine optimal difficulty
        current_difficulty = 0.5
        if interactions:
            recent_content = [self.content_library[i.content_id] for i in interactions[-5:]]
            current_difficulty = np.mean([c.difficulty for c in recent_content])
        
        optimal_difficulty = self.difficulty_controller.calculate_optimal_difficulty(
            recent_scores,
            current_difficulty
        )
        
        # Recommend content for each concept
        curriculum = []
        for concept in learning_path:
            # Find content teaching this concept
            relevant_content = [
                (cid, c) for cid, c in self.content_library.items()
                if concept in c.concepts
            ]
            
            # Filter by difficulty
            suitable_content = [
                (cid, c) for cid, c in relevant_content
                if abs(c.difficulty - optimal_difficulty) < 0.2
            ]
            
            if suitable_content:
                # Prefer content matching learning style
                for cid, c in suitable_content:
                    curriculum.append({
                        'concept': concept,
                        'content_id': cid,
                        'title': c.title,
                        'difficulty': c.difficulty,
                        'estimated_performance': self.predict_performance(student_id, cid)
                    })
        
        return {
            'student_id': student_id,
            'learning_path': learning_path,
            'curriculum': curriculum,
            'optimal_difficulty': optimal_difficulty,
            'concepts_mastered': len(mastered),
            'concepts_to_learn': len(learning_path)
        }


def main():
    """Main execution"""
    # Initialize system
    system = PersonalizedLearningSystem()
    
    # Register students
    students = [
        Student("S001", "Alice", 8, "visual", ["math", "science"], ["reading"]),
        Student("S002", "Bob", 8, "auditory", ["reading", "history"], ["math"])
    ]
    
    for student in students:
        system.register_student(student)
    
    # Add learning content
    content_items = [
        LearningContent("C001", "Intro to Algebra", "math", 0.3, [], ["algebra_basics"], "video"),
        LearningContent("C002", "Linear Equations", "math", 0.5, ["algebra_basics"], ["equations"], "interactive"),
        LearningContent("C003", "Quadratic Equations", "math", 0.7, ["equations"], ["quadratics"], "text"),
    ]
    
    for content in content_items:
        system.add_content(content)
    
    # Simulate interactions
    interactions = [
        StudentInteraction("S001", "C001", datetime.now(), 1800, 0.85, True),
        StudentInteraction("S001", "C002", datetime.now(), 2400, 0.72, True),
    ]
    
    for interaction in interactions:
        system.record_interaction(interaction)
    
    # Generate personalized curriculum
    curriculum = system.generate_personalized_curriculum(
        "S001",
        ["algebra_basics", "equations", "quadratics"]
    )
    
    # Display results
    print("\n" + "="*70)
    print("PERSONALIZED LEARNING CURRICULUM")
    print("="*70)
    print(f"\nStudent: {students[0].name}")
    print(f"Concepts Mastered: {curriculum['concepts_mastered']}")
    print(f"Concepts to Learn: {curriculum['concepts_to_learn']}")
    print(f"Optimal Difficulty: {curriculum['optimal_difficulty']:.2f}")
    
    print("\nLearning Path:")
    for i, concept in enumerate(curriculum['learning_path'], 1):
        print(f"  {i}. {concept}")
    
    print("\nRecommended Curriculum:")
    for item in curriculum['curriculum']:
        print(f"\n  📚 {item['title']}")
        print(f"     Concept: {item['concept']}")
        print(f"     Difficulty: {item['difficulty']:.2f}")
        print(f"     Predicted Performance: {item['estimated_performance']:.2%}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
