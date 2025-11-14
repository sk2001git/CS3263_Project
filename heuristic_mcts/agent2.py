# Usage: ChatGPT 5, Prompt: Can u generate us a file that implements our alpha beta pruning for a minimax under Othello (reference: alphabeta.py)
# Output: This code file, to have a generalised alpha beta agent
# This is same as pure_mcts alpha_beta_agent.py

import time
from OthelloEnv2 import OthelloEnv, OthelloState
from heuristics import aggregate_heuristic

class AlphaBetaAgent:
    def __init__(self, environment: OthelloEnv, heuristic_func: callable, max_depth: int):
        self.env = environment
        self.heuristic = heuristic_func
        self.max_depth = max_depth

    def move(self, state: OthelloState):
        """
        Chooses the best move for the current player using Alpha-Beta pruning.
        """
        legal_actions = self.env.get_actions(state)
        if not legal_actions:
            return None

        best_action = None
        # Start with a very low score, assuming we are the maximizing player.
        best_score = -float('inf')
        alpha = -float('inf')
        beta = float('inf')
        
        current_player = state.next_player

        for action in legal_actions:
            next_state, _ = self.env.step(state, action)
            # We are the maximizing player at the root. The opponent will be minimizing.
            score = self._min_value(next_state, self.max_depth - 1, alpha, beta, current_player)
            
            if score > best_score:
                best_score = score
                best_action = action
            
            # Update alpha for the root node
            alpha = max(alpha, best_score)

        return best_action

    def _max_value(self, state, depth, alpha, beta, original_player):
        if depth == 0 or self.env.is_terminal(state):
            return self.heuristic(state, original_player, self.env)

        legal_actions = self.env.get_actions(state)
        if not legal_actions:
            # If no moves, opponent's turn. It's still a minimizing node from our perspective.
            return self._min_value(state, depth - 1, alpha, beta, original_player)

        max_eval = -float('inf')
        for action in legal_actions:
            next_state, _ = self.env.step(state, action)
            evaluation = self._min_value(next_state, depth - 1, alpha, beta, original_player)
            max_eval = max(max_eval, evaluation)
            alpha = max(alpha, max_eval)
            if beta <= alpha:
                break  # Beta cutoff
        return max_eval

    def _min_value(self, state, depth, alpha, beta, original_player):
        if depth == 0 or self.env.is_terminal(state):
            return self.heuristic(state, original_player, self.env)

        legal_actions = self.env.get_actions(state)
        if not legal_actions:
            # If no moves, opponent's turn. It's still a maximizing node.
            return self._max_value(state, depth - 1, alpha, beta, original_player)

        min_eval = float('inf')
        for action in legal_actions:
            next_state, _ = self.env.step(state, action)
            evaluation = self._max_value(next_state, depth - 1, alpha, beta, original_player)
            min_eval = min(min_eval, evaluation)
            beta = min(beta, min_eval)
            if beta <= alpha:
                break  # Alpha cutoff
        return min_eval