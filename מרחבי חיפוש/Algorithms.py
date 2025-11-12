import numpy as np
from collections import deque

from HaifaEnv import HaifaEnv
from typing import List, Tuple
from heapdict import heapdict

class Node():
  def __init__(self, state: int, action: int, cost: int, parent: 'Node') -> None:
      self.state = state
      self.action = action
      self.cost = cost
      self.parent = parent
      


class Agent():
  def solution(self, env: HaifaEnv, goal: Node):
    """ 
    Returns the solution path from the start state to the goal state.
    Args:
        env: The environment.
        goal: The goal node.
    Returns:
        A list of actions that lead to the goal state.
    """
    actions = []

    curr = goal    
    while curr and curr.parent is not None:
      actions.append(curr.action)
      curr = curr.parent 

    return actions[::-1]


class BFSGAgent(Agent):
    def __init__(self) -> None:
        self.CLOSE = set()
        self.IN_OPEN = set()
        self.OPEN = deque()
        self.expanded_cnt = 0
        
    def search(self, env: HaifaEnv) -> Tuple[List[int], float, int]:
        # reset the environment
        env.reset()
        self.CLOSE.clear()
        self.IN_OPEN.clear()
        self.OPEN.clear()
        self.expanded_cnt = 0
        
                
        start_node = Node(env.s, -1, 0, None)
        self.OPEN.append(start_node)
        self.IN_OPEN.add(start_node.state)
        if env.is_final_state(start_node.state):
            return self.solution(env, start_node), float(start_node.cost), self.expanded_cnt
            
        while self.OPEN:
            node = self.OPEN.popleft()
            state = node.state
            self.IN_OPEN.remove(state)

            self.CLOSE.add(state)
            self.expanded_cnt += 1

            # expanding the state
            for action, (succ, step_cost, terminated) in env.succ(state).items():
                step_cost = 0 if step_cost is None else step_cost
                if succ is None or succ in self.CLOSE or succ in self.IN_OPEN:
                    continue

                child = Node(succ, action, node.cost + step_cost, node)

                if env.is_final_state(succ):
                    return self.solution(env, child), float(child.cost), self.expanded_cnt

                self.OPEN.append(child)
                self.IN_OPEN.add(succ)
        

class UCSAgent(Agent):
    def __init__(self) -> None:
        self.CLOSE = set()
        self.OPEN = heapdict()
        self.node_map = {}
        self.expanded_cnt = 0

    def search(self, env: HaifaEnv) -> Tuple[List[int], float, int]:
        # reset the environment
        env.reset()
        self.CLOSE.clear()
        self.node_map.clear()
        self.OPEN.clear()
        self.expanded_cnt = 0
        
        start_node = Node(env.s, -1, 0, None)
        self.OPEN[start_node.state] = (start_node.cost, start_node.state)
        self.node_map[start_node.state] = start_node

        while self.OPEN:
            _, (cost, state) = self.OPEN.popitem()
            node = self.node_map[state]
            
            self.CLOSE.add(state)
            
            if env.is_final_state(state):
                return self.solution(env, node), float(node.cost), self.expanded_cnt
            
            self.expanded_cnt += 1
            
            # expanding the state
            for action, (succ, step_cost, terminated) in env.succ(state).items():
                if succ is None or succ in self.CLOSE:
                    continue

                step_cost = 0 if step_cost is None else step_cost
                new_cost = node.cost + step_cost

                if (succ not in self.OPEN) or (new_cost < self.OPEN[succ][0]):
                    child = Node(succ, action, new_cost, node)
                    self.OPEN[succ] = (new_cost, succ)
                    self.node_map[succ] = child




class WeightedAStarAgent(Agent):
    
    def __init__(self):
        self.CLOSE = set()
        self.OPEN = heapdict()
        self.node_map = {}
        self.expanded_cnt = 0
    
    def search(self, env: HaifaEnv, h_weight: float) -> Tuple[List[int], float, int]:
        # reset the environment
        env.reset()
        self.CLOSE.clear()
        self.node_map.clear()
        self.OPEN.clear()
        self.expanded_cnt = 0
        
        def h_HAIFA(state: int, env: HaifaEnv, goal_states: List[int], c_passway: float = 100) -> float:
            row, col = env.to_row_col(state)
            manhattan_distances = [
                abs(row - r) + abs(col - c)
                for g in goal_states
                for r, c in [env.to_row_col(g)]
            ]
            return min(min(manhattan_distances), c_passway)

        goal_states = [s for s in range(env.nS) if env.is_final_state(s)]

        start_node = Node(env.s, -1, 0, None)
        h_val = h_HAIFA(env.s, env, goal_states)
        f_val = (1 - h_weight) * start_node.cost + h_weight * h_val

        self.OPEN[start_node.state] = (f_val, start_node.state)
        self.node_map[start_node.state] = start_node

        while self.OPEN:
            _, (f_curr, state) = self.OPEN.popitem()
            node = self.node_map[state]

            self.CLOSE.add(state)

            if env.is_final_state(state):
                return self.solution(env, node), float(node.cost), self.expanded_cnt

            self.expanded_cnt += 1
            
            # expanding the state
            for action, (succ, step_cost, terminated) in env.succ(state).items():
                if succ is None:
                    continue

                step_cost = 0 if step_cost is None else step_cost
                new_g = node.cost + step_cost
                h_succ = h_HAIFA(succ, env, goal_states)
                new_f = (1 - h_weight) * new_g + h_weight * h_succ

                # if successor not in OPEN or CLOSED
                if succ not in self.OPEN and succ not in self.CLOSE:
                    child = Node(succ, action, new_g, node)
                    self.OPEN[succ] = (new_f, succ)
                    self.node_map[succ] = child
    
                # if successor in OPEN
                elif succ in self.OPEN:
                    curr_f, _ = self.OPEN[succ]
                    if new_f < curr_f:
                        child = Node(succ, action, new_g, node)
                        self.OPEN[succ] = (new_f, succ)
                        self.node_map[succ] = child

                # if successor in CLOSED
                elif succ in self.CLOSE:
                    existing_node = self.node_map[succ]
                    existing_f = (1 - h_weight) * existing_node.cost + h_weight * h_HAIFA(succ, env, goal_states)
                    if new_f < existing_f:
                        child = Node(succ, action, new_g, node)
                        self.OPEN[succ] = (new_f, succ)
                        self.node_map[succ] = child
                        self.CLOSE.remove(succ)

        # no solution
        return [], float('inf'), self.expanded_cnt    
    


class AStarAgent(Agent):
    
    def __init__(self):
        self.weighted_A_star_agent = WeightedAStarAgent()

    def search(self, env: HaifaEnv) -> Tuple[List[int], float, int]:
        return self.weighted_A_star_agent.search(env, h_weight=0.5)
