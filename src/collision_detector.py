# collision_detector.py
class CollisionDetector:
    def __init__(self, agents):
        self.agents = agents

    def check_collisions(self):
        pos_map = {}
        collisions = []
        for agent in self.agents:
            pos = agent.current_pos
            if pos in pos_map:
                collisions.append((pos_map[pos], agent))
            else:
                pos_map[pos] = agent
        return collisions

    def resolve_collisions(self, collisions):
        for a1, a2 in collisions:
            if len(a1.path.waypoints) <= len(a2.path.waypoints):
                a2.replan_due_to_collision()
            else:
                a1.replan_due_to_collision()