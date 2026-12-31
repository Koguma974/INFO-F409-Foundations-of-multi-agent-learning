Reproduction of Bowling and Veloso, Rational and Convergent Learning in Stochastic Games
ULB F409 Foundations of MultiAgent Learning, project.

core     the game interface, the learners PHC WoLF and QLearning, the experiment loop
display  the plots of the report, one function per figure of the paper
games    one file per game of the paper, each one exposes an experiment function
figures  the four figures of the paper, produced by main.py
experiments  the search of the learning rates and its result files, the
         scripts that test the values the paper does not give
resources  the reproduced paper and the planning of the project
report   the latex template of the course report, one tex file per section

How to run
1. create a virtual environment with numpy and matplotlib, example
   python3 -m venv .venv
   .venv/bin/pip install numpy matplotlib
2. run one experiment from this folder
   python3 main.py pennies
   python3 main.py rps
   python3 main.py gridworld
   python3 main.py soccer
   python3 main.py all
The figures are saved in figures. Pennies rps and gridworld take a few
minutes, soccer is the long one, 50 training runs of one million steps.

What is in the paper and what is not
The paper gives the ratios between the learning rates but not their
values. We kept alpha 0.02, delta_win 0.00005 and delta_loss 0.0001 for
the matrix games, the ratio 2 of the paper, with the 1 over visits
decrease tuned by a tau parameter per domain. Both algorithms of a
comparison always get the same alpha, the same delta family and the
same decay. The gridworld and soccer use the ratio 4 with alpha 0.01,
delta_win 0.001 and delta_loss 0.004.
See experiments/tuning.md for how the values were searched, and
inconsistencies.md for everything we did differently from the paper.
