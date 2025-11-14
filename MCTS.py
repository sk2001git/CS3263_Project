from typing import Callable, Any
from OthelloEnv import Environment
import math
import random

class MonteCarloTree:
    def __init__(self, root_state: Any, environment:Environment, heuristic: Callable):
        self.environment = environment
        self.root_nodes = [MonteCarloTreeNode(None, root_state)] # Normally we will repeat searches at every node. But here, we memoise it to save time
        self.heuristic = heuristic
        self.nodes = [self.root_nodes[0]]
    
    def search_node(self, state:Any):
        print("\tSearching for Node")
        for node in self.nodes:
            if state == node.state:
                return node
        print("\tNo Node found")
        return None

    def selection(self, node):
        print("\tSelecting Node")
        curr_node = node
        while not curr_node.isLeaf:
            curr_node = curr_node.best_child()
        print(f"\tSelected node:\n{curr_node.state}")
        return curr_node
        
    def expand(self, node):
        print(f"\tExpanding Node: {node}")
        legal_actions = self.environment.get_actions(node.state)
        [print(f"player: {action.player}, tile: {action.tile}") for action in legal_actions]
        children = node.expand([self.environment.step(self.environment.copy_state(node.state), action)[0] for action in legal_actions]) 
        self.nodes += children
        for child in children:
            for i in range(len(self.root_nodes)):
                if child.state == self.root_nodes[i].state:
                    self.merge_root(child, i)
        return random.choice(children) 

    def simulate(self, node, depth=float('inf')):
        print(f"\tSimulating Node: {node}")
        copy_state = self.environment.copy_state(node.state)
        curr_state = copy_state
        original_player = node.state.next_player

        count = 0
        while (not self.environment.is_terminal(curr_state)) and (count < depth):
            if count % 5 == 0:
                print(f"\tExploring... Depth: {count}/{depth}")
            actions = self.environment.get_actions(curr_state)
            if not actions:  # No legal moves
                self.environment._change_player(curr_state)
                continue
            random_action = random.choice(actions)
            self.environment.step(curr_state, random_action)
            count += 1
        
        if self.environment.is_terminal(curr_state):
            winner = self.environment.decide_win(curr_state)
            
            if winner == original_player:
                return 1 
            elif winner == 'Draw':
                return 0 
            else:
                return -1  
        else:
            print(f"\tDepth limit reached, using heuristic evaluation")
            heuristic_score = self.heuristic(curr_state, original_player)
            return heuristic_score
    
    def backpropagate(self, node, score):
        if node is None:
            return
        curr_node = node
        curr_score = score
        while not curr_node.parent is None:
            curr_node.n_visited += 1
            if curr_score  == 1:
                curr_node.wins += 1
            elif curr_score == -1:
                curr_node.losses += 1
            elif curr_score == 0:
                curr_node.draws += 1
            else:
                if curr_score > 0:
                    curr_node.wins += abs(curr_score)
                    curr_node.draws += (1 - abs(curr_score))
                else:
                    curr_node.losses += abs(curr_score)
                    curr_node.draws += (1 - abs(curr_score))
            curr_score = -curr_score
            curr_node = curr_node.parent
            
        curr_node.n_visited += 1

    def step(self, node, depth=float('inf')):
        chosen = self.selection(node)
        if self.environment.is_terminal(chosen.state):
            return chosen
        chosen_ones_son = self.expand(chosen)
        print(chosen_ones_son)
        score = self.simulate(chosen_ones_son, depth = depth)
        self.backpropagate(chosen_ones_son, score)
    
    def train(self, state, n_iters, depth=float('inf')):
        node = self.search_node(state)
        if node is None:
            node = MonteCarloTreeNode(None, state)
            self.nodes.append(node)
            self.root_nodes.append(node)
        
        for i in range(n_iters):
            if i % 5 == 0:
                print(f"Progress: {i}/{n_iters}")
            self.step(node, depth)

    def merge_root(self, child, rootindex):
        print(f"Merging nodes. new: {child}, parent: {child.parent} exiting node index: {rootindex}.")
        if rootindex == 0:
            return
        node = self.root_nodes.pop(rootindex)
        print(f"\tChild state: \n{child.state}\n\tExisting state: \n{node.state}")

        parent = child.parent

        node.parent = parent
        parent.children.pop(parent.children.index(child))
        parent.children += [node]

        curr_node = parent
        while not curr_node is None:
            print(curr_node)
            curr_node.wins = sum([child.wins for child in curr_node.children])
            curr_node.losses = sum([child.losses for child in curr_node.children])
            curr_node.draws = sum([child.draws for child in curr_node.children])
            curr_node.n_visited = sum([child.n_visited for child in curr_node.children])
            curr_node = curr_node.parent

    def move(self, state, n_iters=30, depth=30):
        print("Processing move")
        if self.environment.is_terminal(state):
            print("State is already terminal")
            raise ValueError("State is already terminal")
        node = self.search_node(state)
        if node is None:
            print("Node not found, training from scratch")
            self.train(state, n_iters, depth)
            node = self.search_node(state)
        else:
            print(f"Found Node\n{node.state}")
            print(f"Children: {len(node.children)}")
            # If node has no children or hasn't been explored much, train more
            if len(node.children) == 0 or node.n_visited < n_iters:
                print(f"Training node (visited={node.n_visited})...")
                self.train(state, n_iters, depth)
                node = self.search_node(state)
        
        best_child = node.best_child()
        if best_child == node:
            print("Warning: best_child is the node itself, returning None")
            return None
        return self.environment.get_transition_action(node.state, best_child.state)


class MonteCarloTreeNode:
    def __init__(self, parent:Any, state:Any):
        self.state = state
        self.children = []
        self.parent = parent
        self.isLeaf = True
        self.wins = 0
        self.losses = 0
        self.draws = 0
        self.n_visited = 0
        self.n_visited = 0

    def best_child(self):
        if self.isLeaf:
            return self
        if len(self.children) == 0:
            print(f"STATE IS TERMINAL\nState: {self.state}")
            return self
        self.children.sort(key=lambda node: node.calc_rating())
        return self.children[-1]

    def calc_rating(self):
        if self.n_visited == 0 or self.parent is None or self.parent.n_visited == 0:
            return float('inf')
        win_rate = (self.wins + 0.5 * self.draws) / self.n_visited if self.n_visited > 0 else 0
        exploration = math.sqrt(2 * math.log(self.parent.n_visited) / self.n_visited)
        return win_rate + exploration
    
    def expand(self, children_states):
        self.isLeaf = False
        self.children = [MonteCarloTreeNode(self, state) for state in children_states] 
        return self.children