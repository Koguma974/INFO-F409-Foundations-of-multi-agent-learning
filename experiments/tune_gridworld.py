"""Search of the learning rates for the gridworld.

The paper gives no values, so we test a few (delta_win, delta_loss, tau)
combinations and keep the one whose trajectory spans the whole 100000
steps and ends converged on the paper equilibrium. The results are
written in results_gridworld.txt.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from games.gridworld import Gridworld
from core.agent import WoLF
from core import run


def main():
    """Run the gridworld with a few rate triples and report the endings."""
    game = Gridworld()
    initial = game.start()
    lines = []
    lines.append('Final policies at the initial state, actions in N S E W order')
    lines.append('The paper equilibrium is player one East and player two North')
    lines.append('or the mirrored one, player one North and player two West')
    lines.append('')
    for dw, dl, tau in [(0.00005, 0.0002, 100000.0),
                        (0.00003, 0.00012, 100000.0),
                        (0.00002, 0.00008, 100000.0),
                        (0.00001, 0.00004, 100000.0)]:
        np.random.seed(0)

        def make_wolf():
            return WoLF(4, 0.01, dw, dl, gamma=0.9, eps=0.1, tau=tau)

        hist1, hist2 = run.run_self_play(game, make_wolf, 100000,
                                         record_state=initial,
                                         record_every=10)
        line = ('delta_win ' + str(dw) + ' delta_loss ' + str(dl)
                + ' tau ' + str(tau)
                + ' | player one ' + str([round(x, 2) for x in hist1[-1]])
                + ' | player two ' + str([round(x, 2) for x in hist2[-1]]))
        print(line)
        lines.append(line)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'results_gridworld.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == "__main__":
    main()
