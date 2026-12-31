"""The gridworld of Hu and Wellman, a general sum game with two equilibria."""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from core.agent import WoLF
from core import run
from core.game import Game


class Gridworld(Game):
    """Three by three grid, the shared goal sits at the top middle."""

    def __init__(self):
        """Player one starts at S2 bottom left, player two at S1 bottom right."""
        self.size = 3
        self.goal = (0, 1)
        self.starts = [(2, 0), (2, 2)]

    def nb_actions(self):
        """Four actions, north south east and west."""
        return 4

    def start(self):
        """Both players in their corner."""
        return (self.starts[0], self.starts[1])

    def move(self, pos, action):
        """Return the target square of one player, indexes out of the grid."""
        row, col = pos
        if action == 0:
            return (row - 1, col)   # north
        if action == 1:
            return (row + 1, col)   # south
        if action == 2:
            return (row, col + 1)   # east
        return (row, col - 1)       # west

    def step(self, state, joint):
        """A move into the other player fails, both moves fail on the same square.

        North from a starting square only works half the time.
        The player who enters the goal gets 1, the other gets 0.
        """
        pos1, pos2 = state
        targets = [pos1, pos2]
        for i in range(2):
            action = joint[i]
            # north is uncertain at the starting squares
            if action == 0 and state[i] == self.starts[i]:
                if np.random.random() < 0.5:
                    continue
            target = self.move(state[i], action)
            # walls stop the move
            if target[0] < 0 or target[0] >= self.size:
                continue
            if target[1] < 0 or target[1] >= self.size:
                continue
            # a move into the other player fails
            if target == state[1 - i]:
                continue
            targets[i] = target
        # both moves fail on the same square
        if targets[0] == targets[1]:
            targets = [pos1, pos2]
        # the player who reaches the goal ends the episode
        for i in range(2):
            if targets[i] == self.goal:
                if i == 0:
                    return (1, 0), None
                return (0, 1), None
        return (0, 0), (targets[0], targets[1])


def experiment(nb_steps=100000, alpha=0.01, delta_win=0.00003,
               delta_loss=0.00012, tau=100000.0, eps=0.1, seed=0,
               record_every=10):
    """Run WoLF in self play and return the policies at the initial state.

    The ratio delta_loss over delta_win is 4 as in the paper for the
    other domains. The rates were slowed down and tuned so the
    trajectory spans the whole run like in figure 3a of the paper, see
    the experiments folder.
    """
    np.random.seed(seed)
    game = Gridworld()
    initial = game.start()

    def make_wolf():
        return WoLF(4, alpha, delta_win, delta_loss, gamma=0.9, eps=eps,
                    tau=tau)

    hist1, hist2 = run.run_self_play(game, make_wolf, nb_steps,
                                     record_state=initial,
                                     record_every=record_every)
    return hist1, hist2


if __name__ == "__main__":
    from display import plots

    hist1, hist2 = experiment()
    # the paper plots Pr(East) on the horizontal axis and Pr(North) vertical
    points1 = [(p[2], p[0]) for p in hist1]
    points2 = [(p[2], p[0]) for p in hist2]
    plots.plot_trajectory([points1, points2], ["Player 1", "Player 2"],
                          "Pr(East)", "Pr(North)", "Gridworld")
