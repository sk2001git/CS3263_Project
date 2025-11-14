# AI Usage: We ask AI based on our implemented code for MCTS.py to write one that can be trained fast with our given heuristic
# Usage: Gemini 2.5 Pro, Prompt:  Given our MCTStwo.py setup with heuristic, how can correct the othello env so that we can train on it
# Output: This code file 

from typing import Callable, Any, Dict
import math
import random
import pickle


class MonteCarloTreeNode:
    def __init__(self, parent: 'MonteCarloTreeNode', state: Any, C: float = 1.41):
        self.state = state
        self.parent = parent
        self.children: list['MonteCarloTreeNode'] = []
        self.is_leaf = True
        self.wins = 0.0
        self.n_visited = 0
        self.C = C

    def best_child(self) -> 'MonteCarloTreeNode':
        if not self.children:
            return self

        log_parent_visits = math.log(self.n_visited) if self.n_visited > 0 else 0

        def ucb_score(node: 'MonteCarloTreeNode'):
            if node.n_visited == 0:
                return float('inf')
            win_rate = node.wins / node.n_visited
            exploration = self.C * math.sqrt(log_parent_visits / node.n_visited)
            return win_rate + exploration

        return max(self.children, key=ucb_score)

class MonteCarloTree:
    def __init__(self, environment: Any, heuristic: Callable):
        self.environment = environment
        self.heuristic = heuristic
        self.nodes: Dict[Any, MonteCarloTreeNode] = {}
        self.root = None

    def selection(self, node: MonteCarloTreeNode) -> MonteCarloTreeNode:
        curr_node = node
        while not curr_node.is_leaf:
            curr_node = curr_node.best_child()
        return curr_node

    def expand(self, node: MonteCarloTreeNode) -> MonteCarloTreeNode:
        if node.n_visited > 0 and not self.environment.is_terminal(node.state):
            legal_actions = self.environment.get_actions(node.state)
            if not legal_actions:
                return node

            children_states = [self.environment.step(node.state, action)[0] for action in legal_actions]
            
            new_children_nodes = []
            for state in children_states:
                if state not in self.nodes:
                    new_node = MonteCarloTreeNode(node, state)
                    self.nodes[state] = new_node
                else:
                    new_node = self.nodes[state]
                    new_node.parent = node
                
                new_children_nodes.append(new_node)
            
            node.children = new_children_nodes
            node.is_leaf = False
            
            # After expansion, we need to select one of the new children to simulate.
            if node.children:
                return random.choice(node.children)

        return node

    def _normalize_heuristic_score(self, raw_score: float) -> float:
        """
        Normalizes a raw heuristic score (e.g., -50 to +50) into a
        win probability from 0.0 to 1.0.
        """
        # tanh squashes the score to a [-1, 1] range.
        normalized_score = math.tanh(raw_score / 10.0)
        # Shift the [-1, 1] range to a [0, 1] win chance.
        win_chance = (normalized_score + 1) / 2.0
        return win_chance

    def simulate(self, node: MonteCarloTreeNode, depth_limit: int) -> float:
        """
        This is the new, unified simulation method.

        - If depth_limit is 0, it evaluates the node directly with the heuristic.
        - If depth_limit > 0, it performs a rollout for 'depth_limit' moves
          and then evaluates the final state with the heuristic.
        """
        # The score must be calculated from the perspective of the player
        player_at_start_of_sim = node.state.next_player
        
        # --- ROLLOUT PHASE ---
        curr_state = self.environment.copy_state(node.state)
        for _ in range(depth_limit):
            if self.environment.is_terminal(curr_state):
                break  # Stop if the game ends during the rollout
            
            actions = self.environment.get_actions(curr_state)
            if not actions: # Player has no moves, pass the turn
                self.environment._change_player(curr_state)
                continue

            # In a simple rollout, we can pick a random action.
            # A "greedy" rollout using the heuristic is better.
            best_action = None
            sim_player = curr_state.next_player
            best_score = -float('inf')

            for action in actions:
                next_state, _ = self.environment.step(curr_state, action)
                score = self.heuristic(next_state, sim_player)
                if score > best_score:
                    best_score = score
                    best_action = action
            
            action_to_take = best_action if best_action is not None else random.choice(actions)
            curr_state, _ = self.environment.step(curr_state, action_to_take)

        winner = self.environment.decide_win(curr_state)
        
        if winner is not None: # Game ended
            if winner == player_at_start_of_sim:
                return 1.0
            elif winner == 'Draw':
                return 0.5
            else:
                return 0.0
        else: # Game did not end, use the heuristic
            raw_score = self.heuristic(curr_state, player_at_start_of_sim)
            return self._normalize_heuristic_score(raw_score)

    def backpropagate(self, node: MonteCarloTreeNode, score: float):
        """
        Propagates the simulation result back up the tree.
        The score is always from the perspective of the player who just moved.
        """
        curr_node = node
        while curr_node is not None:
            curr_node.n_visited += 1
            # The score for the parent is (1 - score of child) because it's the opponent's turn.
            curr_node.wins += score
            score = 1.0 - score 
            curr_node = curr_node.parent

    def _step(self, node: MonteCarloTreeNode, depth_limit: int):
        # 1. Selection: Traverse the tree to find the best leaf node.
        leaf_node = self.selection(node)

        # 2. Expansion: If the leaf is not terminal and has been visited, create its children.
        # It might return one of the new children or the leaf itself.
        node_to_evaluate = self.expand(leaf_node)
        
        # If the game is over at the selected leaf, we get the true score.
        if self.environment.is_terminal(node_to_evaluate.state):
            winner = self.environment.decide_win(node_to_evaluate.state)
            
            # The score must be from the perspective of the parent player.
            parent_player = node_to_evaluate.parent.state.next_player if node_to_evaluate.parent else '1'
            
            score = 0.0
            if winner == parent_player: score = 1.0
            elif winner == 'Draw': score = 0.5
            
            self.backpropagate(node_to_evaluate, score)
            return

        # 3. Simulation: Run a simulation from the chosen node.
        # THIS IS THE KEY CHANGE. We now call the new, depth-aware simulate method.
        score = self.simulate(node_to_evaluate, depth_limit)
        
        # 4. Backpropagation: Update the stats of the nodes in the path.
        self.backpropagate(node_to_evaluate, score)

    def train(self, start_state: Any, n_iters: int, depth_limit: int):
        if start_state in self.nodes:
            self.root = self.nodes[start_state]
            self.root.parent = None
        else:
            self.root = MonteCarloTreeNode(None, start_state)
            self.nodes[start_state] = self.root

        for _ in range(n_iters):
            self._step(self.root, depth_limit)

    def move(self, state: Any, n_iters=100, depth=30) -> Any:
        if self.environment.is_terminal(state):
            raise ValueError("Cannot make a move from a terminal state.")

        self.train(state, n_iters, depth)
        
        if not self.root.children:
            # This can happen if no expansion occurred (e.g., only 1 iteration).
            # Fallback to a random move.
            legal_actions = self.environment.get_actions(self.root.state)
            return random.choice(legal_actions) if legal_actions else None

        # Choose the move that leads to the most visited child node.
        best_child = max(self.root.children, key=lambda c: c.n_visited)
        return self.environment.get_transition_action(self.root.state, best_child.state)
    
    # --- Save and Load methods remain the same ---
    def save(self, filepath: str):
        data_to_save = {
            "nodes_data": {
                state: {'wins': node.wins, 'n_visited': node.n_visited}
                for state, node in self.nodes.items()
            }
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data_to_save, f)
        print(f"Agent data saved to {filepath}. Tree size: {len(self.nodes)} nodes.")

    @classmethod
    def load(cls, filepath: str, environment: Any, heuristic: Callable):
        with open(filepath, 'rb') as f:
            saved_data = pickle.load(f)
        
        agent = cls(environment, heuristic)
        for state, data in saved_data["nodes_data"].items():
            node = MonteCarloTreeNode(parent=None, state=state)
            node.wins = data['wins']
            node.n_visited = data['n_visited']
            agent.nodes[state] = node
            
        print(f"Agent data loaded from {filepath}. Tree size: {len(agent.nodes)} nodes.")
        return agent