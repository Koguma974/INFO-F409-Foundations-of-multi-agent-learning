"""Run the experiments of the paper reproduction and save the figures.

Usage from this folder
python3 main.py pennies
python3 main.py rps
python3 main.py gridworld
python3 main.py soccer
python3 main.py all
"""

import os
import sys

from display import plots
from games import pennies, rps, gridworld, soccer

FIGURES = "figures"


def run_pennies():
    """Figure 2a of the paper, matching pennies."""
    hist_phc, hist_wolf = pennies.experiment()
    plots.plot_probability([hist_phc[0], hist_wolf[0]], ["PHC", "WoLF"],
                           "Matching pennies", level=0.5,
                           save=os.path.join(FIGURES, "pennies.png"))


def run_rps():
    """Figure 2b of the paper, rock paper scissors."""
    hist_phc, hist_wolf = rps.experiment()
    plots.plot_simplex([hist_phc[0], hist_wolf[0]], ["PHC", "WoLF"],
                       "Rock paper scissors",
                       save=os.path.join(FIGURES, "rps.png"))


def run_gridworld():
    """Figure 3a of the paper, the gridworld of Hu and Wellman."""
    hist1, hist2 = gridworld.experiment()
    # player one reads on Pr(East), player two on Pr(West), like the
    # mirrored axes of the paper
    points1 = [(p[2], p[0]) for p in hist1]
    points2 = [(p[3], p[0]) for p in hist2]
    plots.plot_gridworld(points1, points2,
                         save=os.path.join(FIGURES, "gridworld.png"))


def run_soccer(nb_runs=50):
    """Figure 3b of the paper, the soccer game of Littman."""
    players, rates, stds = soccer.experiment(nb_runs=nb_runs)
    plots.plot_bars(rates, stds, players, "Soccer",
                    save=os.path.join(FIGURES, "soccer.png"))


def main(name):
    """Run one experiment or all of them."""
    os.makedirs(FIGURES, exist_ok=True)
    if name == "pennies":
        run_pennies()
    if name == "rps":
        run_rps()
    if name == "gridworld":
        run_gridworld()
    if name == "soccer":
        run_soccer()
    if name == "all":
        run_pennies()
        run_rps()
        run_gridworld()
        run_soccer()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
