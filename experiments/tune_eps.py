"""Effect of the exploration epsilon on the RPS spiral.

The paper says the exploration is not critical, see the footnote of
Table 1. We check it: same WoLF rates as the report figure, three
epsilon values. The figure is saved in this folder, it is not one of
the figures of the paper.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt

from games.rps import RPS
from core.agent import WoLF
from core import run


def main():
    """Run WoLF on RPS with three epsilon values and plot the three spirals."""
    game = RPS()
    eps_list = [0.1, 0.02, 0.005]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for k, eps in enumerate(eps_list):
        np.random.seed(0)

        def make_wolf():
            return WoLF(3, 0.005, 0.0000125, 0.000025, eps=eps, tau=400000.0)

        hist1, hist2 = run.run_self_play(game, make_wolf, 1000000,
                                         record_every=100)
        ax = axes[k]
        ax.plot([p[0] for p in hist1], [p[1] for p in hist1],
                c='tab:orange', lw=0.5)
        ax.axhline(1.0 / 3.0, ls='--', c='k', lw=0.8)
        ax.axvline(1.0 / 3.0, ls='--', c='k', lw=0.8)
        ax.set_xlim(0, 0.7)
        ax.set_ylim(0, 0.7)
        ax.set_title('eps ' + str(eps))
        n = len(hist1)
        devs = []
        for f in [0.1, 0.5, 0.9]:
            seg = hist1[int(n * f):int(n * f) + 500]
            devs.append(round(float(np.mean([abs(p[0] - 1.0 / 3.0)
                                             + abs(p[1] - 1.0 / 3.0)
                                             for p in seg])), 2))
        print('eps', eps, '| radius at 10 50 90 pct:', devs)
    plt.suptitle('WoLF trajectory in RPS for different exploration levels')
    here = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(here, 'rps_eps_comparison.png'), dpi=120,
                bbox_inches='tight')
    print('saved in experiments/')


if __name__ == "__main__":
    main()
