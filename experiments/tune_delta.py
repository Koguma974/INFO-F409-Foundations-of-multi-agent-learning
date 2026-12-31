"""Effect of the policy step size on the RPS spiral.

The paper gives no values for the rates, only their ratios. This script
shows what delta changes: the radius of the trajectory. Three panels,
delta_win in 1.25e-5 5e-5 2e-4, always with the ratio 2 of the paper.
The figure is saved in this folder, it is not one of the figures of the
paper.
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
    """Run WoLF on RPS with three delta sizes and plot the three spirals."""
    game = RPS()
    delta_list = [0.0000125, 0.00005, 0.0002]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for k, dw in enumerate(delta_list):
        np.random.seed(0)

        def make_wolf():
            return WoLF(3, 0.005, dw, 2 * dw, eps=0.1, tau=400000.0)

        hist1, hist2 = run.run_self_play(game, make_wolf, 1000000,
                                         record_every=100)
        ax = axes[k]
        ax.plot([p[0] for p in hist1], [p[1] for p in hist1],
                c='tab:orange', lw=0.5)
        ax.axhline(1.0 / 3.0, ls='--', c='k', lw=0.8)
        ax.axvline(1.0 / 3.0, ls='--', c='k', lw=0.8)
        ax.set_xlim(0, 0.8)
        ax.set_ylim(0, 0.8)
        ax.set_title('delta_win ' + str(dw) + ', delta_loss ' + str(2 * dw))
        n = len(hist1)
        devs = []
        for f in [0.1, 0.3, 0.5, 0.7, 0.9]:
            seg = hist1[int(n * f):int(n * f) + 500]
            devs.append(round(float(np.mean([abs(p[0] - 1.0 / 3.0)
                                             + abs(p[1] - 1.0 / 3.0)
                                             for p in seg])), 2))
        print('delta_win', dw, '| radius at 10 30 50 70 90 pct:', devs)
    plt.suptitle('WoLF trajectory in RPS for different delta sizes')
    here = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(here, 'rps_delta_comparison.png'), dpi=120,
                bbox_inches='tight')
    print('saved in experiments/')


if __name__ == "__main__":
    main()
