from copy import deepcopy
import numpy as np


def value_iteration(mdp, U_init, epsilon=10 ** (-3)):
    # Given the mdp, the initial utility of each state - U_init,
    # and the upper limit - epsilon.
    # run the value iteration algorithm and
    # return: the U obtained at the end of the algorithms' run.
    #

    # ====== YOUR CODE: ======
    # create Utag as a matrix of the same shape as U_init but with all -inf values
    U = deepcopy(U_init)
    delta = float('inf')
    
    for r in range(mdp.num_row):
        for c in range(mdp.num_col):
            state = (r, c)

            # skip walls
            if mdp.board[r][c] == 'WALL':
                continue

            # set reward for terminal states
            if state in mdp.terminal_states:
                U[r][c] = float(mdp.board[r][c])
                continue

    while delta >= epsilon * (1 - mdp.gamma) / mdp.gamma:
        U_tag = deepcopy(U)
        delta = 0

        for r in range(mdp.num_row):
            for c in range(mdp.num_col):
                state = (r, c)

                # skip walls
                if mdp.board[r][c] == 'WALL' or state in mdp.terminal_states:
                    continue

                # expected utility for each action
                best_action_value = float('-inf')
                
                # through each action in the grid
                # and calculate the expected utility
                for action in mdp.actions:
                    direction_list = ['UP', 'DOWN', 'RIGHT', 'LEFT']
                    probs = mdp.transition_function[action]
                    expected_utility = 0
                    for dir_name, prob in zip(direction_list, probs):
                        next_state = mdp.step(state, dir_name)
                        s_r, s_c = next_state
                        expected_utility += prob * (U[s_r][s_c])

                    # if expected utility is better than the best found so far, update
                    best_action_value = max(best_action_value, expected_utility)

                reward = float(mdp.board[r][c])
                U_tag[r][c] = reward + mdp.gamma * best_action_value

                # update delta
                delta = max(delta, abs(U_tag[r][c] - U[r][c]))

        U = U_tag

    return U
    # ========================


def get_policy(mdp, U):
    # Given the mdp and the utility of each state - U (which satisfies the Belman equation)
    # return: the policy
    #

    # ====== YOUR CODE: ======
    policy = [[None for _ in range(mdp.num_col)] for _ in range(mdp.num_row)]

    # through each state in the grid
    # and determine the best action based on the utility values
    for r in range(mdp.num_row):
        for c in range(mdp.num_col):
            state = (r, c)
            
            # skip walls and terminal states
            if mdp.board[r][c] == 'WALL' or state in mdp.terminal_states:
                policy[r][c] = None
                continue
                
            best_action = None
            best_value = float('-inf')

            # check each action and calculate expected utility
            for action in mdp.actions:
                probs = mdp.transition_function[action]
                directions = list(mdp.actions)

                expected_utility = 0
                for dir_name, prob in zip(directions, probs):
                    next_state = mdp.step(state, dir_name)
                    s_r, s_c = next_state
                    expected_utility += prob * U[s_r][s_c]

                # if expected utility is better than the best found so far, update
                if expected_utility > best_value:
                    best_value = expected_utility
                    best_action = action

            policy[r][c] = best_action

    return policy
    # ========================


def policy_evaluation(mdp, policy):
    # Given the mdp, and a policy
    # return: the utility U(s) of each state s
    #

    # ====== YOUR CODE: ======
    state_to_idx = {}
    idx_to_state = {}
    index = 0

    # map all non-wall states to indices
    for r in range(mdp.num_row):
        for c in range(mdp.num_col):
            if mdp.board[r][c] == 'WALL':
                continue
            state = (r, c)
            state_to_idx[state] = index
            idx_to_state[index] = state
            index += 1

    n = len(state_to_idx)
    P = np.zeros((n, n))  # transition probability matrix
    R = np.zeros(n)       # reward vector

    # Iterate through all states and fill P and R
    for idx in range(n):
        state = idx_to_state[idx]
        r, c = state
        R[idx] = float(mdp.board[r][c])

        # terminal state
        if state in mdp.terminal_states:
            P[idx, :] = 0
            R[idx] = float(mdp.board[r][c])
            continue
        
        # get the action from the policy
        action = policy[r][c]
        if action is None:
            continue

        probs = mdp.transition_function[action]
        directions = list(mdp.actions)

        # fill the transition probabilities for the current state
        # based on the action probabilities
        for dir_name, prob in zip(directions, probs):
            next_state = mdp.step(state, dir_name)
            if next_state in state_to_idx:
                next_idx = state_to_idx[next_state]
                P[idx][next_idx] += prob


    
    # solving (I - gamma* P) U = R
    I = np.eye(n)
    A = I - mdp.gamma * P
    U_flat = np.linalg.solve(A, R)

    # map flat utility vector back to grid shape
    U = [[0.0 for _ in range(mdp.num_col)] for _ in range(mdp.num_row)]
    for state, idx in state_to_idx.items():
        r, c = state
        U[r][c] = U_flat[idx]

    return U
    # ========================


def policy_iteration(mdp, policy_init):
    # Given the mdp, and the initial policy - policy_init
    # run the policy iteration algorithm
    # return: the optimal policy
    #

    # ====== YOUR CODE: ======
    policy = deepcopy(policy_init)
    unchanged = False

    while not unchanged:
        U = policy_evaluation(mdp, policy)

        unchanged = True

        # iterate through all states and update the policy
        # based on the current utility values
        for r in range(mdp.num_row):
            for c in range(mdp.num_col):
                state = (r, c)

                # skip walls and terminal states
                if mdp.board[r][c] == 'WALL' or state in mdp.terminal_states:
                    continue

                current_action = policy[r][c]
                best_action = None
                best_value = float('-inf')

                # check each action and calculate expected utility
                for action in mdp.actions:
                    probs = mdp.transition_function[action]
                    directions = list(mdp.actions)

                    expected_utility = 0
                    for dir_name, prob in zip(directions, probs):
                        next_state = mdp.step(state, dir_name)
                        s_r, s_c = next_state
                        expected_utility += prob * U[s_r][s_c]

                    # if expected utility is better than the best found so far, update
                    if expected_utility > best_value:
                        best_value = expected_utility
                        best_action = action

                # if the best action is different from the current action, update the policy
                if best_action != current_action:
                    policy[r][c] = best_action
                    unchanged = False

    return policy

    # ========================



"""For this functions, you can import what ever you want """
from itertools import product
from termcolor import colored

def get_all_policies(mdp, U, epsilon=10 ** (-3)):  # You can add more input parameters as needed
    # Given the mdp, and the utility value U (which satisfies the Belman equation)
    # print / display all the policies that maintain this value
    # (a visualization must be performed to display all the policies)
    #
    # return: the number of different policies
    #

    # ====== YOUR CODE: ======
    
    # for each state we store list of valid actions
    action_choices = get_all_valid_actions(mdp, U, epsilon)

    # generating all valid policies
    policies = generate_policies(action_choices)

    # display policies
    for policy in policies:
        mdp.print_policy(policy)

    return len(policies)
    # ========================


def get_policy_for_different_rewards(mdp, epsilon=10 ** (-3)):  # You can add more input parameters as needed
    # Given the mdp
    # print / displas the optimal policy as a function of r
    # (reward values for any non-finite state)
    #

    # ====== YOUR CODE: ======
    def round_policy(policy):
        """ Convert a policy grid to a tuple of tuples to allow hashing """
        return tuple(tuple(cell for cell in row) for row in policy)

    def combine_policies(policies):
        """Combine multiple policies into a single grid of sets of actions"""
        combined = [[set() for _ in range(mdp.num_col)] for _ in range(mdp.num_row)]
        for policy in policies:
            for r in range(mdp.num_row):
                for c in range(mdp.num_col):
                    combined[r][c].add(policy[r][c])
        return combined

    step = 0.01
    r_values = np.round(np.arange(-5.00, 5.0 + step, step), 2)

    last_policies_set = set()
    changing_r_values = []
    different_policies = []
    
    # iterate through different reward values
    for r in r_values:
        # update MDP board to reflect the current reward value
        for row in range(mdp.num_row):
            for col in range(mdp.num_col):
                if mdp.board[row][col] not in ('WALL', '+1', '-1') and (row, col) not in mdp.terminal_states:
                    mdp.board[row][col] = str(r)

        # initialize utility values
        U_init = [[0.0 for _ in range(mdp.num_col)] for _ in range(mdp.num_row)]
        U = value_iteration(mdp, U_init, epsilon)
        
        # get all valid actions based on the utility values
        action_choices = get_all_valid_actions(mdp, U, epsilon) 
        all_policies = generate_policies(action_choices)
        
        # round policies to avoid floating point issues
        policy_set = set()
        for policy in all_policies:
            policy_set.add(round_policy(policy))

        # if the set of policies is different from the last one, combine and store
        if policy_set != last_policies_set:
            combined = combine_policies(all_policies)
            different_policies.append(combined)
            changing_r_values.append(float(round(r, 2)))
            last_policies_set = policy_set

    # print the policies for each changing r value
    for i in range(len(changing_r_values)):
        if i == len(changing_r_values) - 1:
            print(f"---- {changing_r_values[i]:.2f} <= r < 5 ----")
        else:
            print(f"---- {changing_r_values[i]:.2f} <= r < {changing_r_values[i + 1]:.2f} ----")   
        print_combined_policy(mdp, different_policies[i])
    
    # resetting the board to default values
    for row in range(mdp.num_row):
        for col in range(mdp.num_col):
            if mdp.board[row][col] not in ('WALL', '+1', '-1') and (row, col) not in mdp.terminal_states:
                mdp.board[row][col] = str(0.04)
      
    return changing_r_values
    # ========================

def generate_policies(grid_choices):
    """ Generate all possible policies based on the grid choices """
    rows = []
    for row in grid_choices:
        rows.append(list(product(*row)))
    return list(product(*rows))


def get_all_valid_actions(mdp, U, epsilon):
    """ Get all valid actions for each state based on the utility values """
    action_symbols = {'UP': 'U', 'DOWN': 'D', 'RIGHT': 'R', 'LEFT': 'L'}

    # for each state we store list of valid actions
    action_choices = []
    
    # iterate through each state in the grid
    # and determine the valid actions based on the utility values
    for r in range(mdp.num_row):
        row_choices = []
        for c in range(mdp.num_col):
            state = (r, c)
            
            # skip walls and terminal states
            if mdp.board[r][c] == 'WALL' or state in mdp.terminal_states:
                row_choices.append([None])  # Fixed
                continue
            
            # calculate expected utility for each action
            action_utils = {}
            for action in mdp.actions:
                expected_utility = 0
                probs = mdp.transition_function[action]
                directions = list(mdp.actions)

                for dir_name, prob in zip(directions, probs):
                    next_state = mdp.step(state, dir_name)
                    s_r, s_c = next_state
                    expected_utility += prob * U[s_r][s_c]

                action_utils[action] = expected_utility

            # find the maximum utility value
            max_utility = max(action_utils.values())

            # keep all actions within epsilon
            valid_actions = [action_symbols[a] for a, u in action_utils.items() if abs(u - max_utility) <= epsilon]
            row_choices.append(valid_actions)
        
        # append the choices for the current row
        action_choices.append(row_choices)
    
    return action_choices

def print_combined_policy(mdp, combined_policy):
    """ Print the combined policy in a formatted way """
    res = ""
    for r in range(mdp.num_row):
        res += "|"
        for c in range(mdp.num_col):
            cell = mdp.board[r][c]
            if cell == 'WALL':
                val = "WALL"
            elif (r, c) in mdp.terminal_states:
                val = cell
            else:
                actions = combined_policy[r][c]
                val = "\\".join(sorted(a for a in actions if a is not None))
                if not val:
                    val = "."

            val = val[:7].ljust(7)
            if cell == 'WALL':
                res += " " + colored(val, 'blue') + " |"
            elif (r, c) in mdp.terminal_states:
                res += " " + colored(val, 'red') + " |"
            else:
                res += " " + val + " |"
        res += "\n"
    print(res)