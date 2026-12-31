"""The soccer game of Littman, a large zero sum game with a ball."""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from core.agent import PHC, WoLF, QLearning
from core.game import Game


class Soccer(Game):
    """Field of four rows and five columns, the players fight for one ball.

    Player A scores into the right goal, player B into the left goal.
    A goal cell is the middle of the side walls.
    """

    def __init__(self):
        """Field size and the goal cells of both players."""
        self.rows = 4
        self.cols = 5
        self.left_goal = [(1, 0), (2, 0)]
        self.right_goal = [(1, 4), (2, 4)]

    def nb_actions(self):
        """Five actions, north south east west and stay."""
        return 5

    def start(self):
        """Random distinct cells outside the goals, the ball is random."""
        cells = []
        for row in range(self.rows):
            for col in range(1, self.cols - 1):
                cells.append((row, col))
        # the middle cells of the side walls are goals, never used as starts
        index1 = int(np.random.randint(len(cells)))
        while True:
            index2 = int(np.random.randint(len(cells)))
            if index2 != index1:
                break
        ball = int(np.random.randint(2))
        return (cells[index1], cells[index2], ball)

    def move(self, pos, action):
        """Return the target square, the stay action returns the same square."""
        if action == 4:
            return pos
        row, col = pos
        if action == 0:
            return (row - 1, col)
        if action == 1:
            return (row + 1, col)
        if action == 2:
            return (row, col + 1)
        return (row, col - 1)

    def inside(self, pos):
        """True when the cell is on the field."""
        return 0 <= pos[0] < self.rows and 0 <= pos[1] < self.cols

    def step(self, state, joint):
        """Actions in random order, moving into the opponent gives it the ball.

        The player who carries the ball into the opposite goal scores 1
        and the other scores minus 1, the episode ends.
        """
        pos = [state[0], state[1]]
        ball = state[2]
        order = [0, 1]
        if np.random.random() < 0.5:
            order = [1, 0]
        for i in order:
            target = self.move(pos[i], joint[i])
            # walls and staying inside the field
            if not self.inside(target):
                continue
            # moving into the opponent fails, the opponent gets the ball
            if target == pos[1 - i]:
                ball = 1 - i
                continue
            pos[i] = target
        # the player with the ball scores into the opposite goal
        if ball == 0 and pos[0] in self.right_goal:
            return (1, -1), None
        if ball == 1 and pos[1] in self.left_goal:
            return (-1, 1), None
        return (0, 0), (pos[0], pos[1], ball)


def train(game, nb_steps, alpha, delta_win, delta_loss, tau, kind='WoLF',
          delta_phc=None):
    """Train two identical agents in self play and return them.

    Kind is WoLF or PHC. PHC uses delta_loss as its constant delta,
    or delta_phc when it is given, like PHC W in the paper.
    """
    if kind == 'WoLF':
        def make():
            return WoLF(5, alpha, delta_win, delta_loss, gamma=0.9,
                        tau=tau)
    else:
        delta = delta_phc if delta_phc is not None else delta_loss

        def make():
            return PHC(5, alpha, delta, gamma=0.9, tau=tau)
    agents = [make() for _ in range(2)]
    state = game.start()
    for t in range(nb_steps):
        joint = (int(agents[0].select(state)), int(agents[1].select(state)))
        payoffs, next_state = game.step(state, joint)
        agents[0].update(state, joint[0], payoffs[0], next_state)
        agents[1].update(state, joint[1], payoffs[1], next_state)
        if next_state is None:
            state = game.start()
        else:
            state = next_state
    return agents


def evaluate(game, agent, nb_challenger_steps=50000, nb_games=1000):
    """Fix the policy of the agent and measure its worst case result.

    The agent plays its policy without exploration, the paper says its
    policy was fixed. A Q learning challenger trains against it, then
    both play greedy games. Return the percent of games won by the agent.
    """
    agent.eps = 0.0   # fixed policy during the whole evaluation
    challenger = QLearning(5, alpha=0.2, gamma=0.9, eps=0.2)
    state = game.start()
    for t in range(nb_challenger_steps):
        joint = (int(agent.select(state)), int(challenger.select(state)))
        payoffs, next_state = game.step(state, joint)
        challenger.update(state, joint[1], payoffs[1], next_state)
        if next_state is None:
            state = game.start()
        else:
            state = next_state
    # the challenger now plays greedy too
    challenger.eps = 0.0
    wins = 0
    state = game.start()
    for g in range(nb_games):
        for step in range(500):
            joint = (int(agent.select(state)), int(challenger.select(state)))
            payoffs, next_state = game.step(state, joint)
            if next_state is None:
                if payoffs[0] == 1:
                    wins += 1
                state = game.start()
                break
            state = next_state
        else:
            # greedy policies can cycle without scoring, the game is lost
            state = game.start()
    agent.eps = 0.1   # restore the exploration for the next training round
    return 100.0 * wins / nb_games


def experiment(nb_runs=50, nb_steps=1000000, alpha=0.01, delta_win=0.001,
               delta_loss=0.004, tau=1000000.0):
    """Run train and evaluate for WoLF, WoLF 2x and PHC.

    The rates are the tuned soccer ones, the ratio delta_loss over
    delta_win is 4 as in the paper.
    Like in the paper the training continues for 250000 steps with a
    snapshot every 50000 steps and the worst snapshot is kept.
    Return the mean and the standard deviation of the win rates.
    """
    game = Soccer()
    players = ['WoLF', 'WoLF 2x', 'PHC L', 'PHC W']
    rates = []
    stds = []
    for player in players:
        scores = []
        for run_index in range(nb_runs):
            steps = nb_steps
            kind = 'WoLF'
            if player == 'WoLF 2x':
                steps = 2 * nb_steps
            if player.startswith('PHC'):
                kind = 'PHC'
            delta = delta_win if player == 'PHC W' else delta_loss
            agents = train(game, steps, alpha, delta_win, delta_loss,
                           tau, kind, delta_phc=delta)
            # continue training with snapshots, keep the worst policy
            best = 100.0
            state = game.start()
            for snapshot in range(5):
                for t in range(50000):
                    joint = (int(agents[0].select(state)),
                             int(agents[1].select(state)))
                    payoffs, next_state = game.step(state, joint)
                    agents[0].update(state, joint[0], payoffs[0], next_state)
                    agents[1].update(state, joint[1], payoffs[1], next_state)
                    if next_state is None:
                        state = game.start()
                    else:
                        state = next_state
                score = evaluate(game, agents[0])
                if score < best:
                    best = score
            scores.append(best)
        mean = float(np.mean(scores))
        std = float(np.std(scores))
        print(player, '| mean', round(mean, 1), '| std', round(std, 1))
        rates.append(mean)
        stds.append(std)
    return players, rates, stds


if __name__ == "__main__":
    experiment()
