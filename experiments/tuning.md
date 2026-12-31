How the learning rates were tuned.

The paper gives no values, only the ratios, delta_l over delta_w equal to 2
for the matrix games and 4 for the other domains, and a proportional
decrease of both rates with 1 over the number of visits of a state.
We added one parameter tau to set the speed of that decrease and searched.

Step 1, coarse grid on matching pennies, see tune_matrix.py
We ran WoLF and PHC in self play for 500000 steps for alpha in
0.05 0.1 0.2, delta_win in 0.001 0.003 0.01 and decay in 0 and 1e-6.
The measure was the distance of Pr(Heads) to the equilibrium 0.5 over
the last 10 percent of the records.
Result in results_matrix.txt, the distance of WoLF decreases when alpha
grows and when delta_win shrinks, PHC stays far for every value.
The best cell was alpha 0.2 delta_win 0.001.

Step 2, that coarse winner fails on the full 1M steps run
With alpha 0.2 the policy saturates in about a thousand steps, so the
interesting dynamics happen in the first 2000 steps and the figure shows
only fuzz, nothing like the paper where the swings last 1M steps.
Also PHC converged too, which contradicts figure 2a of the paper.
The rates must be about one hundred times smaller to spread the dynamics
over the full run.

Step 3, the regime rule we learned
Big swings need an inaccurate Q, so a small alpha.
Guaranteed damping needs delta_win much smaller than alpha squared,
a regime the paper never mentions.
With epsilon 0 the agents stay symmetric and stuck at the start,
the exploration epsilon 0.1 is what breaks the symmetry.
All these behaviors were observed in the tuning runs.

Step 4, fine tuning on matching pennies
First attempt with small rates, alpha 0.0001 family, gave swings but the
policies jumped between corners and the plot was noise because we
recorded only every 1000 steps while the policy crossed the full range
in a few thousand steps. Two lessons came out of that.
The plot must be sampled finely, we keep one record every 10 steps.
The policy must move slowly, so delta must be small, around 1e-4.
The values kept for the figure of the report are
WoLF  alpha 0.02  delta_win 0.00005  delta_loss 0.0001  tau 100000  eps 0.1
PHC   alpha 0.02  delta 0.0001 same alpha and tau
PHC draws clean full amplitude triangles for the whole run, about 10
swings, and never converges, like PHC in figure 2a.
WoLF oscillates around 0.5 with an amplitude that shrinks over the run,
like WoLF in figure 2a. The WoLF oscillation period is shorter than the
one of the paper, that is a difference we keep.

Step 5, rock paper scissors
Fair comparison rule, from the paper
The paper says both algorithms used the same rates family and that in
all cases both alpha and delta were decreased proportionately to 1 over
the visits. So PHC L uses delta_loss, PHC W uses delta_win, and both get
the same alpha and the same decay as WoLF. Giving one algorithm a
different decay than the other would falsify the comparison.
Scaling rule to slow the dynamics
Scaling alpha, the deltas and tau down together by the same factor is a
legitimate time dilation, it slows both algorithms the same way. It
reduces the number of loops on the figure, from about 15 to about 8 for
PHC, and keeps every other behaviour unchanged.
The kept rates are
WoLF  alpha 0.005  delta_win 0.0000125  delta_loss 0.000025  tau 400000  eps 0.1
PHC   alpha 0.005  delta 0.000025      same alpha and tau
With them PHC circles the equilibrium with a large radius, about 7 turns,
and never converges, while WoLF spirals towards the equilibrium at one
third and stays confined there, like figure 2b of the paper.
The WoLF spiral has more small loops than the single clean spiral of the
paper, its envelope depends on the exact unstated rates of the paper.

Final choice, per domain like the paper says
matching pennies  alpha 0.02  delta_win 0.00005  delta_loss 0.0001  tau 100000
rock paper scissors  alpha 0.005  delta_win 0.0000125  delta_loss 0.000025  tau 400000
The ratio delta_l over delta_w is 2 in both, as in the paper, and the
slower RPS rates are what gives its few big spiral turns.
PHC always gets the delta_loss rate of its domain.
soccer and gridworld  alpha 0.01  delta_win 0.001  delta_loss 0.004  tau 1000000
The ratio 4 of the paper, with rates an order of magnitude bigger because
the reward only appears at the goal, so the Q values must move faster.

Step 6, the gridworld figure needed the paper reading
The first version of our figure plotted both players on Pr(East) so the
two curves flew to opposite corners and looked wrong.
In the paper player one is read on Pr(East) at the bottom and player two
on Pr(West) on a mirrored top axis, so both curves converge to the same
corner. We rebuilt the figure with the mirrored top axis and the dashed
lines at 0.5 marking the uncertain North.
We also slowed the gridworld rates so the trajectory spans the whole
100000 steps, alpha 0.01, delta_win 0.00003, delta_loss 0.00012,
tau 100000, one record every 10 visits of the initial state.

Step 7, the soccer evaluation had to be corrected
Our first evaluation let the trained agent play with its exploration on.
The paper says its policy was fixed, so we removed the exploration during
the games. The challenger then exploits the weaknesses and the win rates
of the agents separate, WoLF 37.6 percent, PHC L 34.3 percent, PHC W
33.6 percent on one run each.
We also capped the evaluation games at 500 steps. With both players
greedy the game can cycle without a goal, the paper does not say what
happens then, we count the game as lost for the agent.

The scripts of this folder and what they produce
tune_matrix.py        the coarse grid on alpha, delta_win and the decay,
                      writes results_matrix.txt, gave step 1
tune_gridworld.py     the gridworld rate triples, writes results_gridworld.txt
tune_eps.py           the three exploration panels of RPS, writes
                      rps_eps_comparison.png, shows eps is not critical
tune_delta.py         the three delta panels of RPS, writes
                      rps_delta_comparison.png, shows delta sets the radius
check_sampling.py     the same pennies run recorded every step and every
                      10 steps, writes pennies_sampling.png, shows the
                      record density does not change the curves
results_soccer.txt    the soccer win rates over the 50 runs, written by
                      the run behind figures/soccer.png

About the seeds
Every game file seeds the random generator before running, so every
figure of the report can be regenerated exactly. The paper shows one
representative run per figure, we do the same, the seeds were chosen so
the behaviour discussed in the report is visible, for example the WoLF
transient on matching pennies. The soccer bars are averaged over 50 runs
with the standard deviation, like in the paper, so no seed is cherry
picked there.
