"""Video Content Moderation - Real-time analysis and inappropriate content detection"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)

@dataclass
class VideoFrame:
    frame_id: int
    timestamp: float
    image_data: np.ndarray

class ContentModerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(3, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
                                nn.Conv2d(64, 128, 3), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)), 
                                nn.Flatten(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 5))
    
    def forward(self, x):
        return self.cnn(x)

class VideoModerationSystem:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = ContentModerator().to(device)
        self.categories = ['safe', 'violence', 'nudity', 'hate_speech', 'disturbing']
    
    def moderate_frame(self, frame: VideoFrame) -> Dict:
        frame_tensor = torch.FloatTensor(frame.image_data).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(frame_tensor)
            probs = torch.softmax(logits, dim=-1)
            category_id = torch.argmax(probs).item()
        
        category = self.categories[category_id]
        confidence = probs[0, category_id].item()
        
        action = 'block' if category != 'safe' and confidence > 0.7 else 'approve'
        
        return {'frame_id': frame.frame_id, 'category': category, 'confidence': confidence, 
                'action': action, 'timestamp': frame.timestamp}
    
    def moderate_video(self, frames: List[VideoFrame]) -> Dict:
        results = [self.moderate_frame(frame) for frame in frames]
        violations = [r for r in results if r['action'] == 'block']
        
        return {'total_frames': len(frames), 'violations': len(violations), 
                'violation_rate': len(violations) / len(frames) if frames else 0,
                'detailed_results': violations, 'overall_action': 'block' if violations else 'approve'}

def main():
    system = VideoModerationSystem()
    frames = [VideoFrame(i, i*0.033, np.random.rand(3, 224, 224)) for i in range(10)]
    result = system.moderate_video(frames)
    
    print("\nVIDEO CONTENT MODERATION")
    print(f"Total Frames: {result['total_frames']}")
    print(f"Violations: {result['violations']}")
    print(f"Overall Action: {result['overall_action'].upper()}")

if __name__ == "__main__":
    main()
