from Agent import Agent, AgentGreedy
from WarehouseEnv import WarehouseEnv, manhattan_distance
import random
import time


# TODO: section a : 3
def smart_heuristic(env: WarehouseEnv, robot_id: int):

    robot = env.get_robot(robot_id)
    opponent = env.get_robot((robot_id + 1) % 2)
    alpha = 2
    beta = 6
    gamma = 12
    delta_credit = robot.credit - opponent.credit
    package_value = 0

    if robot.package is not None:
        package_origin = robot.package.position
        package_destination = robot.package.destination
        reward = manhattan_distance(package_origin, package_destination) * 2
        distance_to_destination = manhattan_distance(robot.position, package_destination)
        package_value = reward - distance_to_destination

    else:
        max_package_value = 0

        for package in env.packages:

            if package.on_board:
                package_origin = package.position
                package_destination = package.destination
                potential_reward = manhattan_distance(package_origin, package_destination) * 2
                distance_to_package = manhattan_distance(robot.position, package.position)
                current_package_value = potential_reward - distance_to_package
                max_package_value = max(max_package_value, current_package_value)
        
        package_value = max(0, max_package_value)

    min_distance_to_charge = float('inf')

    for charge_station in env.charge_stations:
        distance = manhattan_distance(robot.position, charge_station.position)
        min_distance_to_charge = min(min_distance_to_charge, distance)
   
    battery_efficiency = robot.battery / max(1, min_distance_to_charge)
    heuristic_value = alpha * delta_credit + beta * package_value + gamma * battery_efficiency
    
    return heuristic_value


class AgentGreedyImproved(AgentGreedy):

    def heuristic(self, env: WarehouseEnv, robot_id: int):
        return smart_heuristic(env, robot_id)


class AgentMinimax(Agent):
    # TODO: section b : 1
    def run_step(self, env: WarehouseEnv, agent_id, time_limit):

        start_time = time.time()
        best_move = None
        depth = 1
        legal_operators = env.get_legal_operators(agent_id)

        if not legal_operators:
            return None
        
        best_move = legal_operators[0]

        while time.time() - start_time < time_limit * 0.9:
            try:
                current_time = time.time()
                remaining_time = time_limit - (current_time - start_time)
                
                if remaining_time <= 0:
                    break
                search_env = env.clone()
                _, move = self.minimax(search_env, depth, agent_id, agent_id, start_time, time_limit)
                
                if move is not None:
                    best_move = move
                depth += 1
            
            except TimeoutError:
                break
                
        return best_move



    def minimax(self, env: WarehouseEnv, depth, maximizing_player, current_player, start_time, time_limit):
        
        if time.time() - start_time >= time_limit * 0.9:
            raise TimeoutError()
        
        if depth == 0 or env.done():
            return smart_heuristic(env, maximizing_player), None
        
        legal_operators = env.get_legal_operators(current_player)

        if not legal_operators:
            return smart_heuristic(env, maximizing_player), None
        
        best_move = None
        
        if current_player == maximizing_player:
            max_eval = float('-inf')
            
            for operator in legal_operators:
                child_env = env.clone()
                child_env.apply_operator(current_player, operator)
                
                next_player = (current_player + 1) % 2                
                eval_score, _ = self.minimax(child_env, depth - 1, maximizing_player, next_player, start_time, time_limit)
                
                if eval_score > max_eval:
                    max_eval = eval_score
                    best_move = operator
            
            return max_eval, best_move
        
        else:
            min_eval = float('inf')
            
            for operator in legal_operators:
                child_env = env.clone()
                child_env.apply_operator(current_player, operator)
                next_player = (current_player + 1) % 2
                eval_score, _ = self.minimax(child_env, depth - 1, maximizing_player, next_player, start_time, time_limit)
                
                if eval_score < min_eval:
                    min_eval = eval_score
                    best_move = operator
            
            return min_eval, best_move


class AgentAlphaBeta(Agent):

    def run_step(self, env: WarehouseEnv, agent_id, time_limit):
        start_time = time.time()
        best_move = None
        depth = 1
        legal_operators = env.get_legal_operators(agent_id)
        
        if not legal_operators:
            return None
        
        best_move = legal_operators[0]
        
        while time.time() - start_time < time_limit * 0.9:
            try:
                current_time = time.time()
                remaining_time = time_limit - (current_time - start_time)
                
                if remaining_time <= 0:
                    break
                search_env = env.clone()
                _, move = self.alpha_beta(search_env, depth,
                                          float('-inf'),
                                          float('inf'),
                                          agent_id, agent_id, start_time, time_limit)
                
                if move is not None:
                    best_move = move
                depth += 1
            
            except TimeoutError:
                break
        
        return best_move
    

    def alpha_beta(self, env: WarehouseEnv, depth, alpha, beta, maximizing_player, current_player, start_time, time_limit):
        
        if time.time() - start_time >= time_limit * 0.9:
            raise TimeoutError()
        
        if depth == 0 or env.done():
            return smart_heuristic(env, maximizing_player), None
        
        legal_operators = env.get_legal_operators(current_player)
        if not legal_operators:
            return smart_heuristic(env, maximizing_player), None
        
        ordered_moves = self.order_moves(env, legal_operators, current_player, maximizing_player)
        best_move = None
        
        if current_player == maximizing_player:
            max_eval = float('-inf')
            
            for operator in ordered_moves:
                child_env = env.clone()
                child_env.apply_operator(current_player, operator)                
                next_player = (current_player + 1) % 2
                
                eval_score, _ = self.alpha_beta(child_env, depth - 1,
                                                alpha, beta, 
                                                maximizing_player, 
                                                next_player, 
                                                start_time, time_limit)
                
                if eval_score > max_eval:
                    max_eval = eval_score
                    best_move = operator
                
                alpha = max(alpha, eval_score)
                
                if beta <= alpha:
                    break   
            
            return max_eval, best_move
        
        else:
            min_eval = float('inf')
            
            for operator in ordered_moves:
                child_env = env.clone()
                child_env.apply_operator(current_player, operator)
                next_player = (current_player + 1) % 2                
                eval_score, _ = self.alpha_beta(child_env, depth - 1, 
                                                alpha, beta, 
                                                maximizing_player, 
                                                next_player, 
                                                start_time, time_limit)
                
                if eval_score < min_eval:
                    min_eval = eval_score
                    best_move = operator
                
                beta = min(beta, eval_score)
                
                if beta <= alpha:
                    break
            
            return min_eval, best_move


    def order_moves(self, env: WarehouseEnv, operators, current_player, maximizing_player):
        move_values = []
        
        for operator in operators:
            child_env = env.clone()
            child_env.apply_operator(current_player, operator)            
            heuristic_value = smart_heuristic(child_env, maximizing_player)
            move_values.append((operator, heuristic_value))
        
        if current_player == maximizing_player:
            move_values.sort(key=lambda x: x[1], reverse=True)
        else:
            move_values.sort(key=lambda x: x[1])
        
        return [move for move, _ in move_values]


class AgentExpectimax(Agent):

    def run_step(self, env: WarehouseEnv, agent_id, time_limit):
        start_time = time.time()
        best_move = None
        depth = 1
        legal_operators = env.get_legal_operators(agent_id)
        
        if not legal_operators:
            return None
        
        best_move = legal_operators[0]
       
        while time.time() - start_time < time_limit * 0.9:
            try:
                current_time = time.time()
                remaining_time = time_limit - (current_time - start_time)
                
                if remaining_time <= 0:
                    break
                search_env = env.clone()
                _, move = self.expectimax(search_env, depth, agent_id, agent_id, start_time, time_limit)
                
                if move is not None:
                    best_move = move
                depth += 1
            
            except TimeoutError:
                break
        
        return best_move
    
    def expectimax(self, env: WarehouseEnv, depth, maximizing_player, current_player, start_time, time_limit):
        
        if time.time() - start_time >= time_limit * 0.9:
            raise TimeoutError()
        
        if depth == 0 or env.done():
            return smart_heuristic(env, maximizing_player), None
        
        legal_operators = env.get_legal_operators(current_player)
        if not legal_operators:
            return smart_heuristic(env, maximizing_player), None
        
        if current_player == maximizing_player:
            max_eval = float('-inf')
            best_move = None
            
            for operator in legal_operators:
                child_env = env.clone()
                child_env.apply_operator(current_player, operator)                
                next_player = (current_player + 1) % 2                
                eval_score, _ = self.expectimax(child_env, depth - 1,
                                                 maximizing_player, 
                                                 next_player, 
                                                 start_time, time_limit)
                
                if eval_score > max_eval:
                    max_eval = eval_score
                    best_move = operator
            
            return max_eval, best_move
        
        else:
            expected_value = 0.0            
            probabilities = self.get_action_probabilities(legal_operators)
            
            for operator, prob in probabilities.items():
                child_env = env.clone()
                child_env.apply_operator(current_player, operator)                
                next_player = (current_player + 1) % 2                
                eval_score, _ = self.expectimax(child_env, depth - 1, 
                                                maximizing_player, 
                                                next_player, 
                                                start_time, time_limit)                
                expected_value += prob * eval_score
            
            return expected_value, None

    def get_action_probabilities(self, legal_operators):
        
        base_probs = {}
        total_unnormalized = 0.0
        
        for operator in legal_operators:
            
            if operator == "move east" or operator == "pick up":
                base_probs[operator] = 2.0
            
            else:
                base_probs[operator] = 1.0
            
            total_unnormalized += base_probs[operator]
        
        normalized_probs = {}
        
        for operator in legal_operators:
            normalized_probs[operator] = base_probs[operator] / total_unnormalized
        
        return normalized_probs


class AgentHardCoded(Agent):

    def __init__(self):
        self.step = 0
        self.trajectory = ["move north", "move east", "move north", "move north", "pick_up", "move east", "move east",
                           "move south", "move south", "move south", "move south", "drop_off"]
        
    def run_step(self, env: WarehouseEnv, robot_id, time_limit):
        
        if self.step == len(self.trajectory):
            return self.run_random_step(env, robot_id, time_limit)
        
        else:
            op = self.trajectory[self.step]
            if op not in env.get_legal_operators(robot_id):
                op = self.run_random_step(env, robot_id, time_limit)
            self.step += 1
            return op
    
    def run_random_step(self, env: WarehouseEnv, robot_id, time_limit):

        operators, _ = self.successors(env, robot_id)
        return random.choice(operators)