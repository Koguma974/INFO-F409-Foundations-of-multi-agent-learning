"""Rock paper scissors, the second matrix game of Figure 1."""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from core.agent import PHC, WoLF
from core import run
from core.game import Game


class RPS(Game):
    """Zero sum game with three actions and a uniform equilibrium."""

    def __init__(self):
        """Rock beats scissors, scissors beats paper, paper beats rock."""
        self.payoff = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]

    def nb_actions(self):
        """Three actions, rock paper and scissors."""
        return 3

    def start(self):
        """A matrix game has no state."""
        return None

    def step(self, state, joint):
        """Row player gets the payoff, column player gets the opposite."""
        r = self.payoff[joint[0]][joint[1]]
        return (r, -r), None


def experiment(nb_steps=1000000, alpha=0.005, delta_win=0.0000125,
               delta_loss=0.000025, tau=400000.0, eps=0.1, seed=1,
               record_every=100, delta_phc=0.000025):
    """Run PHC and WoLF in self play and return their policy histories.

    Fair comparison rule: both algorithms get the same alpha, the same
    delta family (PHC L uses delta_loss, PHC W delta_win) and the same
    decay. Scaling all of them down together is a legitimate time
    dilation, it slows the rotation to get the few big loops of
    figure 2b. With these rates PHC keeps circling with a large radius
    while WoLF spirals towards the equilibrium at one third.
    The histories are the full policies of player one, the paper plots
    them in the Pr(Rock) Pr(Paper) plane over one million steps.
    """
    np.random.seed(seed)
    game = RPS()

    def make_phc():
        return PHC(3, alpha, delta_phc, eps=eps, tau=tau)

    def make_wolf():
        return WoLF(3, alpha, delta_win, delta_loss, eps=eps, tau=tau)

    hist_phc = run.run_self_play(game, make_phc, nb_steps,
                                 record_every=record_every)
    hist_wolf = run.run_self_play(game, make_wolf, nb_steps,
                                  record_every=record_every)
    return hist_phc, hist_wolf


if __name__ == "__main__":
    from display import plots

    hist_phc, hist_wolf = experiment()
    plots.plot_simplex([hist_phc[0], hist_wolf[0]], ["PHC", "WoLF"],
                       "Rock paper scissors")
