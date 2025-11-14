# http://code.activestate.com/recipes/580698-reversi-othello/

import copy

BOARD_SIZE = 8
DIRX = [-1, 0, 1, -1, 1, -1, 0, 1]
DIRY = [-1, -1, -1, 0, 0, 1, 1, 1]

## Just a data class
class OthelloBoardAction:
    # Tile = (x, y)
    def __init__(self, player, tile):
        self.player = player
        self.tile = tile


## Just a data class
class OthelloState:
    def __init__(self):
        self.board = [['0' for x in range(BOARD_SIZE)] for y in range(BOARD_SIZE)]
        if BOARD_SIZE % 2 == 0: # if board size is even
            z = (BOARD_SIZE - 2) // 2
            self.board[z][z] = '2'
            self.board[BOARD_SIZE - 1 - z][z] = '1'        
            self.board[z][BOARD_SIZE - 1 - z] = '1'
            self.board[BOARD_SIZE - 1 - z][BOARD_SIZE - 1 - z] = '2'
        self.next_player = '1' # Black 1 White 2

    def from_array(next_player, state):
        rtn = OthelloState()
        rtn.next_player = next_player
        rtn.board = state
        return rtn 
    
    def __str__(self):
        s = ""
        m = len(str(BOARD_SIZE - 1))
        for y in range(BOARD_SIZE):
            row = ''
            for x in range(BOARD_SIZE):
                row += self.board[y][x]
                row += ' ' * m
            s += f"{row} {str(y)}\n"
        s +=  "\n"
        row = ''
        for x in range(BOARD_SIZE):
            row += str(x).zfill(m) + ' '
        s+=f"{row}\n"
        s+=f"Next to play: {self.next_player}"
        return s
    
    def __hash__(self):
        return hash(tuple((tuple(tuple(row) for row in self.board), self.next_player)))
    
    def __eq__(self, other):
        if not isinstance(other, OthelloState):
            return False
        return self.board == other.board and self.next_player == other.next_player

class Environment:
    def new_state(self):
        raise NotImplementedError
    def step(self):
        raise NotImplementedError
    def get_actions(self):
        raise NotImplementedError
    def is_legal(self):
        raise NotImplementedError
    def is_terminal(self):
        raise NotImplementedError
    def print_state(self):
        raise NotImplementedError
    def copy_state(self):
        raise NotImplementedError

## Class that manipulates the boards
class OthelloEnv(Environment):

    def _is_on_board(self, x, y):
        return 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE
    

    def new_state(self):
        return OthelloState()
    
    def is_legal(self, state: OthelloState, action: OthelloBoardAction):
        """
        Checks if a move is legal. Now much faster and safer.
        A move is legal if it results in at least one flipped tile.
        """
        return bool(self._get_tiles_to_flip(state, action))

    def _get_tiles_to_flip(self, state: OthelloState, action: OthelloBoardAction):
        """
        A helper function that returns a list of tiles to be flipped for a given move.
        If the move is illegal, it returns an empty list.
        This is a read-only function.
        """
        x_start, y_start = action.tile
        player = action.player
        opponent = '2' if player == '1' else '1'
        
        # A move is only legal if the starting tile is empty
        if not self._is_on_board(x_start, y_start) or state.board[y_start][x_start] != '0':
            return []

        tiles_to_flip = []
        for dx, dy in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
            x, y = x_start + dx, y_start + dy
            line = []
            
            # Trace a line of opponent pieces
            while self._is_on_board(x, y) and state.board[y][x] == opponent:
                line.append((x, y))
                x += dx
                y += dy
            
            # If the line ends with the player's own piece, the move is valid
            if self._is_on_board(x, y) and state.board[y][x] == player:
                tiles_to_flip.extend(line)
        
        return tiles_to_flip
    
    ## IN-PLACE STEP
    def step(self, state:OthelloState, action:OthelloBoardAction): # assuming valid move
        player = action.player
        opponent = '2' if player == '1' else '1'
        x_start, y_start = action.tile

        tiles_to_flip = []
        for dx, dy in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
            x, y = x_start + dx, y_start + dy
            line = []
            while self._is_on_board(x, y) and state.board[y][x] == opponent:
                line.append((x, y))
                x += dx
                y += dy
            
            if self._is_on_board(x, y) and state.board[y][x] == player:
                tiles_to_flip.extend(line)
        
        # Place the player's piece
        state.board[y_start][x_start] = player
        
        # Flip the opponent's pieces
        for x, y in tiles_to_flip:
            state.board[y][x] = player
            
        self._change_player(state)
        return state, len(tiles_to_flip)
    

    def get_actions(self, board:OthelloState):
        sortedNodes = []
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                action = OthelloBoardAction(board.next_player, (x, y))
                if self.is_legal(board, action):
                    sortedNodes.append(action)
        return sortedNodes
    
    def _change_player(self, state:OthelloState):
        if state.next_player == "1":
            state.next_player = "2"
        else:
            state.next_player = "1"
    def _count_flips(self, state:OthelloState, action):
        _, count = self.step(self.copy_state(state), action)
        return count
    
    

    def is_legal(self, state:OthelloState, action:OthelloBoardAction):
        x, y = action.tile
        if not self._is_on_board(x, y) or state.board[y][x] != '0':
            return False
        
        player = action.player
        opponent = '2' if player == '1' else '1'
        
        # Temporarily place the piece to check for flips
        state.board[y][x] = player
        
        found_bracket = False
        for dx, dy in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
            x_check, y_check = x + dx, y + dy
            
            if self._is_on_board(x_check, y_check) and state.board[y_check][x_check] == opponent:
                # Trace the line for a bracketing piece
                while self._is_on_board(x_check, y_check):
                    if state.board[y_check][x_check] == '0':
                        break # Gap, so this direction is invalid
                    if state.board[y_check][x_check] == player:
                        found_bracket = True
                        break # Found a bracketing piece
                    x_check += dx
                    y_check += dy
            if found_bracket:
                break
        
        # IMPORTANT: Reset the board to its original state
        state.board[y][x] = '0'
        return found_bracket

    def is_terminal(self, state:OthelloState):

        if self.get_actions(state): 
            return False
        
        self._change_player(state)
        opponent_has_moves = bool(self.get_actions(state))
        self._change_player(state) 
        return not opponent_has_moves

    def copy_state(self, state:OthelloState):
        new_state = OthelloState.from_array(state.next_player, copy.deepcopy(state.board))
        return new_state
    
    def eval_state(self, state: OthelloState, player):
        player_count = 0
        opponent_count = 0
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                if state.board[y][x] == player:
                    player_count += 1
                elif state.board[y][x] == "0":
                    continue
                else:
                    opponent_count += 1
        return player_count - opponent_count
    
    def decide_win(self, state):
        """Returns '1' if player 1 wins, '2' if player 2 wins, 'Draw' if tied"""
        if not self.is_terminal(state):
            return None
        
        player1_score = self.eval_state(state, '1')
        
        if player1_score > 0:
            return '1'
        elif player1_score < 0:
            return '2'
        else:
            return 'Draw'
            
    def get_transition_action(self, s:OthelloState, s_prime:OthelloState):
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                if s.board[y][x] == "0" and s_prime.board[y][x] != "0":
                    return OthelloBoardAction(s.next_player, (x, y))