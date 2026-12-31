"""Search of the learning rates for the matrix games.

The paper gives the ratios between the rates but never their values,
so we test a grid on matching pennies. We keep the values where WoLF
converges to the equilibrium while PHC keeps oscillating.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from core.agent import WoLF, PHC
from core import run
from games.pennies import Pennies


def distance_to_equilibrium(history, index, target):
    """Mean distance of one probability to its equilibrium value.

    Only the last 10 percent of the records are used, so the value
    measures how close the policy ends up to the equilibrium.
    """
    values = [p[index] for p in history]
    last = values[int(len(values) * 0.9):]
    return float(np.mean([abs(v - target) for v in last]))


def main(nb_steps=500000):
    """Run the grid and write the table in results_matrix.txt."""
    game = Pennies()
    lines = []
    lines.append("Distance of Pr(Heads) to the equilibrium 0.5 on the last 10 percent")
    lines.append("Lower is better for WoLF, PHC must stay far to keep oscillating")
    lines.append("")
    for alpha in [0.05, 0.1, 0.2]:
        for delta_win in [0.001, 0.003, 0.01]:
            for decay in [0.0, 0.000001]:
                delta_loss = 2 * delta_win

                def make_wolf():
                    return WoLF(2, alpha, delta_win, delta_loss, decay=decay)

                hist = run.run_self_play(game, make_wolf, nb_steps)
                wolf_dev = distance_to_equilibrium(hist[0], 0, 0.5)

                def make_phc():
                    return PHC(2, alpha, delta_loss)

                hist = run.run_self_play(game, make_phc, nb_steps)
                phc_dev = distance_to_equilibrium(hist[0], 0, 0.5)
                line = ("alpha " + str(alpha) + " delta_win " + str(delta_win)
                        + " decay " + str(decay)
                        + " | WoLF dev " + str(round(wolf_dev, 3))
                        + " | PHC dev " + str(round(phc_dev, 3)))
                print(line)
                lines.append(line)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "results_matrix.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
