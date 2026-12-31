"""Matching pennies, one of the two matrix games of Figure 1."""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from core.agent import PHC, WoLF
from core import run
from core.game import Game


class Pennies(Game):
    """Zero sum game, the equilibrium is a uniform mixed policy."""

    def __init__(self):
        """Payoff 1 for a match and minus 1 otherwise."""
        self.payoff = [[1, -1], [-1, 1]]

    def nb_actions(self):
        """Two actions, heads and tails."""
        return 2

    def start(self):
        """A matrix game has no state."""
        return None

    def step(self, state, joint):
        """Row player gets the payoff, column player gets the opposite."""
        r = self.payoff[joint[0]][joint[1]]
        return (r, -r), None


def experiment(nb_steps=1000000, alpha=0.02, delta_win=0.00005,
               delta_loss=0.0001, tau=100000.0, eps=0.1, seed=0,
               record_every=10, delta_phc=0.0001):
    """Run PHC and WoLF in self play and return their policy histories.

    The rates follow the ratio 2 of the paper for the matrix games with
    a 1 over visits decay. They were tuned on this game, see the
    experiments folder. Both algorithms get the same alpha, the same
    decay and the same delta family, PHC uses delta_loss like PHC L in
    the paper, so the comparison is fair.
    The histories are the Pr(Heads) of player one, the policy of player
    two looks the same like in the paper.
    """
    np.random.seed(seed)
    game = Pennies()

    def make_phc():
        return PHC(2, alpha, delta_phc, eps=eps, tau=tau)

    def make_wolf():
        return WoLF(2, alpha, delta_win, delta_loss, eps=eps, tau=tau)

    hist_phc = run.run_self_play(game, make_phc, nb_steps,
                                 record_every=record_every)
    hist_wolf = run.run_self_play(game, make_wolf, nb_steps,
                                  record_every=record_every)
    return hist_phc, hist_wolf


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from display import plots

    hist_phc, hist_wolf = experiment()
    plots.plot_probability([hist_phc[0], hist_wolf[0]], ["PHC", "WoLF"],
                           "Matching pennies", level=0.5)
