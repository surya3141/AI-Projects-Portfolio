"""
Autonomous Drone Navigation System
Computer vision-based obstacle avoidance, path planning, and object detection
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DroneState(Enum):
    IDLE = "idle"
    TAKEOFF = "takeoff"
    FLYING = "flying"
    HOVERING = "hovering"
    LANDING = "landing"
    EMERGENCY = "emergency"


@dataclass
class Position3D:
    x: float
    y: float
    z: float
    
    def distance_to(self, other: 'Position3D') -> float:
        return np.sqrt(
            (self.x - other.x)**2 +
            (self.y - other.y)**2 +
            (self.z - other.z)**2
        )


@dataclass
class Obstacle:
    position: Position3D
    radius: float
    is_static: bool = True


class DepthEstimationNet(nn.Module):
    """CNN for monocular depth estimation"""
    
    def __init__(self):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 5, padding=2),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            nn.ConvTranspose2d(64, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        depth = self.decoder(features)
        return depth


class ObjectDetector(nn.Module):
    """YOLO-style object detection"""
    
    def __init__(self, num_classes: int = 20):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, 3, padding=1),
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
            nn.AdaptiveAvgPool2d((7, 7))
        )
        
        self.detection_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes + 5)  # classes + (x, y, w, h, confidence)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        detections = self.detection_head(features)
        return detections


class PathPlanner:
    """A* path planning with obstacle avoidance"""
    
    def __init__(self, grid_size: Tuple[int, int, int], resolution: float = 0.5):
        self.grid_size = grid_size
        self.resolution = resolution
        self.obstacle_map = np.zeros(grid_size)
        
    def add_obstacle(self, obstacle: Obstacle):
        """Add obstacle to map"""
        center = (
            int(obstacle.position.x / self.resolution),
            int(obstacle.position.y / self.resolution),
            int(obstacle.position.z / self.resolution)
        )
        
        radius_cells = int(obstacle.radius / self.resolution)
        
        for x in range(max(0, center[0] - radius_cells), 
                      min(self.grid_size[0], center[0] + radius_cells + 1)):
            for y in range(max(0, center[1] - radius_cells),
                          min(self.grid_size[1], center[1] + radius_cells + 1)):
                for z in range(max(0, center[2] - radius_cells),
                              min(self.grid_size[2], center[2] + radius_cells + 1)):
                    dist = np.sqrt((x - center[0])**2 + (y - center[1])**2 + (z - center[2])**2)
                    if dist <= radius_cells:
                        self.obstacle_map[x, y, z] = 1
    
    def heuristic(self, pos1: Tuple[int, int, int], pos2: Tuple[int, int, int]) -> float:
        """3D Euclidean distance heuristic"""
        return np.sqrt(sum((a - b)**2 for a, b in zip(pos1, pos2)))
    
    def get_neighbors(self, pos: Tuple[int, int, int]) -> List[Tuple[int, int, int]]:
        """Get valid neighboring positions"""
        neighbors = []
        directions = [
            (1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1),
            (1,1,0), (1,-1,0), (-1,1,0), (-1,-1,0),
            (1,0,1), (1,0,-1), (-1,0,1), (-1,0,-1),
            (0,1,1), (0,1,-1), (0,-1,1), (0,-1,-1)
        ]
        
        for dx, dy, dz in directions:
            new_pos = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
            
            if (0 <= new_pos[0] < self.grid_size[0] and
                0 <= new_pos[1] < self.grid_size[1] and
                0 <= new_pos[2] < self.grid_size[2] and
                self.obstacle_map[new_pos] == 0):
                neighbors.append(new_pos)
        
        return neighbors
    
    def plan_path(self, start: Position3D, goal: Position3D) -> List[Position3D]:
        """A* path planning"""
        start_grid = (
            int(start.x / self.resolution),
            int(start.y / self.resolution),
            int(start.z / self.resolution)
        )
        goal_grid = (
            int(goal.x / self.resolution),
            int(goal.y / self.resolution),
            int(goal.z / self.resolution)
        )
        
        from heapq import heappush, heappop
        
        open_set = []
        heappush(open_set, (0, start_grid))
        
        came_from = {}
        g_score = {start_grid: 0}
        f_score = {start_grid: self.heuristic(start_grid, goal_grid)}
        
        while open_set:
            _, current = heappop(open_set)
            
            if current == goal_grid:
                # Reconstruct path
                path = []
                while current in came_from:
                    path.append(Position3D(
                        current[0] * self.resolution,
                        current[1] * self.resolution,
                        current[2] * self.resolution
                    ))
                    current = came_from[current]
                path.reverse()
                return path
            
            for neighbor in self.get_neighbors(current):
                tentative_g = g_score[current] + self.heuristic(current, neighbor)
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self.heuristic(neighbor, goal_grid)
                    heappush(open_set, (f_score[neighbor], neighbor))
        
        return []  # No path found


class DroneController:
    """PID controller for drone movement"""
    
    def __init__(self):
        self.kp = np.array([1.0, 1.0, 1.0])  # Proportional gains
        self.ki = np.array([0.1, 0.1, 0.1])  # Integral gains
        self.kd = np.array([0.5, 0.5, 0.5])  # Derivative gains
        
        self.integral = np.zeros(3)
        self.prev_error = np.zeros(3)
        
    def compute_control(self, current: Position3D, target: Position3D, dt: float) -> np.ndarray:
        """Compute control signals using PID"""
        error = np.array([
            target.x - current.x,
            target.y - current.y,
            target.z - current.z
        ])
        
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt if dt > 0 else np.zeros(3)
        
        control = self.kp * error + self.ki * self.integral + self.kd * derivative
        
        self.prev_error = error
        
        return control


class AutonomousDroneSystem:
    """Complete autonomous drone navigation system"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        logger.info(f"Initializing Autonomous Drone System on {device}")
        
        # AI models
        self.depth_estimator = DepthEstimationNet().to(device)
        self.object_detector = ObjectDetector().to(device)
        
        # Navigation components
        self.path_planner = PathPlanner((200, 200, 100))
        self.controller = DroneController()
        
        # State
        self.state = DroneState.IDLE
        self.current_position = Position3D(0, 0, 0)
        self.target_position = None
        self.current_path = []
        self.obstacles: List[Obstacle] = []
        
    def process_camera_input(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process camera image for depth and objects"""
        with torch.no_grad():
            depth_map = self.depth_estimator(image)
            detections = self.object_detector(image)
        
        return depth_map, detections
    
    def detect_obstacles(self, depth_map: torch.Tensor, detections: torch.Tensor):
        """Detect obstacles from depth and object detection"""
        # Simplified obstacle detection
        depth_array = depth_map.cpu().numpy().squeeze()
        
        # Find close objects (low depth values)
        close_objects = depth_array < 0.3
        
        if np.any(close_objects):
            # Estimate obstacle positions
            y_coords, x_coords = np.where(close_objects)
            for x, y in zip(x_coords[::10], y_coords[::10]):  # Sample
                obstacle_pos = Position3D(
                    self.current_position.x + (x - depth_array.shape[1]//2) * 0.01,
                    self.current_position.y + (y - depth_array.shape[0]//2) * 0.01,
                    self.current_position.z
                )
                obstacle = Obstacle(obstacle_pos, radius=0.5)
                self.obstacles.append(obstacle)
                self.path_planner.add_obstacle(obstacle)
    
    def navigate_to(self, target: Position3D) -> bool:
        """Navigate to target position"""
        logger.info(f"Planning path to {target}")
        
        # Plan path
        self.current_path = self.path_planner.plan_path(
            self.current_position,
            target
        )
        
        if not self.current_path:
            logger.error("No valid path found!")
            return False
        
        self.target_position = target
        self.state = DroneState.FLYING
        return True
    
    def update(self, dt: float) -> Dict:
        """Update drone state"""
        if self.state == DroneState.FLYING and self.current_path:
            # Get next waypoint
            next_waypoint = self.current_path[0]
            
            # Compute control
            control = self.controller.compute_control(
                self.current_position,
                next_waypoint,
                dt
            )
            
            # Update position (simplified physics)
            self.current_position.x += control[0] * dt
            self.current_position.y += control[1] * dt
            self.current_position.z += control[2] * dt
            
            # Check if reached waypoint
            if self.current_position.distance_to(next_waypoint) < 0.5:
                self.current_path.pop(0)
                if not self.current_path:
                    self.state = DroneState.HOVERING
                    logger.info("Destination reached!")
        
        return {
            'position': self.current_position,
            'state': self.state.value,
            'waypoints_remaining': len(self.current_path),
            'obstacles_detected': len(self.obstacles)
        }


def main():
    """Main execution"""
    # Initialize system
    drone = AutonomousDroneSystem()
    
    # Add some obstacles
    obstacles = [
        Obstacle(Position3D(10, 10, 5), 2.0),
        Obstacle(Position3D(20, 15, 5), 1.5),
        Obstacle(Position3D(30, 20, 7), 2.5)
    ]
    
    for obs in obstacles:
        drone.path_planner.add_obstacle(obs)
    
    # Set target
    target = Position3D(50, 50, 10)
    
    # Navigate
    if drone.navigate_to(target):
        print("\n" + "="*60)
        print("AUTONOMOUS DRONE NAVIGATION")
        print("="*60)
        print(f"Start: {drone.current_position}")
        print(f"Target: {target}")
        print(f"Path waypoints: {len(drone.current_path)}")
        
        # Simulate navigation
        for step in range(100):
            status = drone.update(dt=0.1)
            
            if step % 10 == 0:
                print(f"\nStep {step}:")
                print(f"  Position: ({status['position'].x:.2f}, "
                      f"{status['position'].y:.2f}, {status['position'].z:.2f})")
                print(f"  State: {status['state']}")
                print(f"  Waypoints remaining: {status['waypoints_remaining']}")
            
            if status['state'] == 'hovering':
                break
        
        print("\n" + "="*60)


if __name__ == "__main__":
    main()
