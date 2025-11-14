# AI Usage: We ask AI based on our implemented code for MCTS.py to correct it and write one that plays to the end
# Usage: Gemini 2.5 Pro, Prompt: Based on MCTS.py, and our OthelloEnv.py to write a corrected MCTS.py
# Output: This code file 


"""
This file contains the implementation of a Monte Carlo Tree Search (MCTS) agent.

This specific version uses a pure, non-heuristic random rollout for the simulation phase.
The agent's intelligence emerges from the statistics gathered over many simulations,
rather than from a pre-defined evaluation function for non-terminal states.
"""

from typing import Callable, Any, Dict, List
import math
import random
import pickle

class MonteCarloTreeNode:
    """
    A node in the Monte Carlo Search Tree.
    
    Attributes:
        state: The game state represented by this node.
        parent: The parent node in the tree.
        children: A list of child nodes.
        is_leaf: A boolean indicating if the node has been expanded.
        wins: The number of simulated wins from this node (from the perspective of the player who moved TO this state).
        n_visited: The number of times this node has been visited during simulations.
        C: The exploration parameter (Cp) for the UCB1 formula.
    """
    def __init__(self, parent: 'MonteCarloTreeNode', state: Any, C: float = 1.414):
        self.state = state
        self.parent = parent
        self.children: List['MonteCarloTreeNode'] = []
        self.is_leaf = True
        self.wins = 0.0
        self.n_visited = 0
        self.C = C

    def best_child(self) -> 'MonteCarloTreeNode':
        """
        Selects the best child node using the UCB1 (Upper Confidence Bound 1) formula.
        This balances exploitation (choosing nodes with high win rates) and
        exploration (choosing nodes that have been visited less often).
        """
        if not self.children:
            return self

        # Avoid log(0)
        log_parent_visits = math.log(self.n_visited) if self.n_visited > 1 else 0

        def ucb_score(node: 'MonteCarloTreeNode'):
            if node.n_visited == 0:
                return float('inf')  # Ensure unvisited nodes are selected first
            
            # Exploitation part: win rate from the parent's perspective.
            # node.wins is the score for the player who *moved to* this node.
            # The parent wants to maximize its own win rate, which is (1 - child_win_rate).
            # However, MCTS backpropagation already handles this by alternating the score.
            # So, we just need to maximize the child's recorded win rate.
            win_rate = node.wins / node.n_visited
            
            # Exploration part
            exploration = self.C * math.sqrt(log_parent_visits / node.n_visited)
            
            return win_rate + exploration

        return max(self.children, key=ucb_score)


class MonteCarloTree:
    """
    The main class for the MCTS agent, orchestrating the four steps:
    Selection, Expansion, Simulation, and Backpropagation.
    """
    def __init__(self, environment: Any, heuristic: Callable = None):
        """
        Initializes the MCTS agent.
        
        Args:
            environment: The game environment, which must have methods like
                         `get_actions`, `step`, `is_terminal`, etc.
            heuristic: (Optional) A heuristic function. In this pure MCTS version,
                       this is ignored by the simulate method but kept for API consistency.
        """
        self.environment = environment
        self.heuristic = heuristic
        self.nodes: Dict[Any, MonteCarloTreeNode] = {}
        self.root = None

    def selection(self, node: MonteCarloTreeNode) -> MonteCarloTreeNode:
        """
        Phase 1: Select a leaf node by repeatedly choosing the best child.
        """
        current_node = node
        while not current_node.is_leaf:
            current_node = current_node.best_child()
        return current_node

    def expand(self, node: MonteCarloTreeNode) -> MonteCarloTreeNode:
        """
        Phase 2: If the node is not terminal, create its children.
        """
        # Expand only if the node has been visited at least once (after its first simulation)
        # and the game is not over at this node.
        if node.n_visited > 0 and not self.environment.is_terminal(node.state):
            legal_actions = self.environment.get_actions(node.state)
            if not legal_actions:
                # If no actions are possible but the game isn't over, it's a "pass" turn.
                return node

            for action in legal_actions:
                next_state, _ = self.environment.step(node.state, action)
                
                # Create a new node for the resulting state if it's not already in our tree.
                if next_state not in self.nodes:
                    child_node = MonteCarloTreeNode(parent=node, state=next_state)
                    self.nodes[next_state] = child_node
                else:
                    # Link the existing node as a child of the current node
                    child_node = self.nodes[next_state]
                    child_node.parent = node
                
                node.children.append(child_node)
            
            node.is_leaf = False
            
            # After expansion, select one of the new children to simulate.
            if node.children:
                return random.choice(node.children)

        return node

    def simulate(self, node: MonteCarloTreeNode) -> float:
        """
        Phase 3: Perform a random rollout from the given node until the game ends.
        """
        # The score must be calculated from the perspective of the player
        # whose turn it was at the *start* of the simulation.
        player_at_start_of_sim = node.state.next_player
        
        current_state = self.environment.copy_state(node.state)

        # Rollout Phase: Play randomly until a terminal state is reached.
        while not self.environment.is_terminal(current_state):
            actions = self.environment.get_actions(current_state)
            
            if not actions:
                # If a player has no moves, they must pass their turn.
                self.environment._change_player(current_state)
                continue

            random_action = random.choice(actions)
            current_state, _ = self.environment.step(current_state, random_action)

        # Evaluation Phase: The game has ended. Determine the score.
        winner = self.environment.decide_win(current_state)
        
        if winner == player_at_start_of_sim:
            return 1.0  # A win for the player who started the simulation
        elif winner == 'Draw':
            return 0.5  # A draw
        else:
            return 0.0  # A loss for the player

    def backpropagate(self, node: MonteCarloTreeNode, score: float):
        """
        Phase 4: Propagate the simulation result back up the tree.
        """
        current_node = node
        while current_node is not None:
            current_node.n_visited += 1
            # The score is always from the perspective of the player who just moved.
            current_node.wins += score
            # The score for the parent is (1 - score of child) because it's the opponent's turn.
            score = 1.0 - score 
            current_node = current_node.parent

    def _step(self, node: MonteCarloTreeNode):
        """Performs one full iteration of the MCTS algorithm."""
        # 1. Selection
        leaf_node = self.selection(node)

        # 2. Expansion
        node_to_evaluate = self.expand(leaf_node)
        
        # 3. Simulation
        score = self.simulate(node_to_evaluate)
        
        # 4. Backpropagation
        self.backpropagate(node_to_evaluate, score)

    def train(self, start_state: Any, n_iters: int):
        """Builds the search tree from a given state for a number of iterations."""
        if start_state in self.nodes:
            self.root = self.nodes[start_state]
            self.root.parent = None  # Detach from previous parts of the tree
        else:
            self.root = MonteCarloTreeNode(None, start_state)
            self.nodes[start_state] = self.root

        for _ in range(n_iters):
            self._step(self.root)

    def move(self, state: Any, n_iters=100) -> Any:
        """
        The main public method. Given a game state, it runs MCTS for a number
        of iterations and returns the best-found action.
        """
        if self.environment.is_terminal(state):
            raise ValueError("Cannot make a move from a terminal state.")

        self.train(state, n_iters)
        
        if not self.root.children:
            # This can happen if no expansion occurred (e.g., game ends immediately).
            # Fallback to a random move.
            legal_actions = self.environment.get_actions(self.root.state)
            return random.choice(legal_actions) if legal_actions else None

        # Choose the move leading to the most visited child node. This is generally
        # more robust than choosing the child with the highest win rate.
        best_child = max(self.root.children, key=lambda c: c.n_visited)
        
        return self.environment.get_transition_action(self.root.state, best_child.state)
    
    def save(self, filepath: str):
        """
        Saves the learned knowledge of the agent to a file.
        Only saves the essential statistics (wins, visits) for each state
        to keep the file size small and avoid recursion errors during pickling.
        """
        data_to_save = {
            "nodes_data": {
                state: {'wins': node.wins, 'n_visited': node.n_visited}
                for state, node in self.nodes.items()
            }
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data_to_save, f)
        print(f"\nAgent data saved to {filepath}. Tree size: {len(self.nodes)} nodes.")

    @classmethod
    def load(cls, filepath: str, environment: Any, heuristic: Callable = None):
        """
        Loads a previously saved agent.
        Reconstructs the node dictionary from the saved statistics.
        """
        try:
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
        except FileNotFoundError:
            print(f"No agent data found at {filepath}. Creating a new agent.")
            return cls(environment, heuristic)