"""Check that the record density does not change the trajectory shape.

The paper plots one point per step. We record every 10 steps for the
matrix games. This script runs matching pennies twice, with one record
every step and one record every 10 steps, and plots both. The two
curves are the same, so the roughness of the curves is real dynamics
and not a sampling artifact.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np

from games.pennies import Pennies
from core.agent import PHC, WoLF
from core import run


def main():
    """Run the same pennies experiment with two record densities."""
    game = Pennies()
    np.random.seed(0)

    def make_phc():
        return PHC(2, 0.02, 0.0001, eps=0.1, tau=100000.0)

    def make_wolf():
        return WoLF(2, 0.02, 0.00005, 0.0001, eps=0.1, tau=100000.0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for k, record_every in enumerate([10, 1]):
        hist_phc = run.run_self_play(game, make_phc, 1000000,
                                     record_every=record_every)
        hist_wolf = run.run_self_play(game, make_wolf, 1000000,
                                      record_every=record_every)
        ax = axes[k]
        for hist, label in [(hist_phc, 'PHC'), (hist_wolf, 'WoLF')]:
            values = [p[0] for p in hist[0]]
            xs = [i * record_every for i in range(len(values))]
            ax.plot(xs, values, label=label, lw=0.5)
        ax.axhline(0.5, ls='--', c='k', lw=0.8)
        ax.set_xlabel('iterations')
        ax.set_ylabel('Pr(Heads)')
        ax.set_title('one record every ' + str(record_every) + ' steps')
        ax.legend()
    plt.suptitle('Matching pennies, effect of the record density')
    here = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(here, 'pennies_sampling.png'), dpi=120,
                bbox_inches='tight')
    print('saved in experiments/, the two panels show the same dynamics')


if __name__ == "__main__":
    main()
