Inconsistencies and missing details found while reproducing the paper
Bowling and Veloso, Rational and Convergent Learning in Stochastic Games.

1. The WoLF criterion has two contradictory versions inside the paper
The text of section 4.2 says the agent is losing when the expected value of
the current policy is smaller than the one of the average policy, and the
larger learning rate delta_l is used then.
Table 2 writes the opposite, it uses delta_l when the current policy value
is larger than the average policy value.
The two cannot be true at the same time. We follow the text version,
learn fast while losing, which is also the version of the journal paper.
Note for honesty, the two conditions are written differently in our code
history but one of our edits was a no op, the condition stayed the text one
all along. What actually changed the behavior was the learning rates.

2. The learning rates are never given
The paper only gives ratios, delta_l over delta_w equal to 2 for the matrix
games and 4 for the other domains, plus a proportional decrease of both
alpha and delta with 1 over the number of visits of the state.
The speed of that decrease is not specified, the paper only says the exact
proportion varied between domains. We introduced a tau parameter per domain
and searched it in the experiments folder.

3. Convergence is very sensitive to the rates
Without a real decay, WoLF only converges when delta_win is very small
compared to alpha squared, which is not a regime the paper mentions.
With the 1 over visits decay the picture changes completely and the values
that reproduce the figure were found by search, see experiments.

4. The exploration of step a is not specified
Table 1 says select the action with some exploration and a footnote says
the issue is not critical. We use a uniform random action with probability
eps 0.1 on top of the policy.

5. Gamma is never stated
No gamma for the matrix games, we use 0 since there is no next state.
No gamma for the gridworld and soccer, we use 0.9, the usual choice.

6. The policy update leaves a detail open
Table 1 says update and constrain the policy to a legal probability
distribution but does not say how. We clip the negative values then
renormalize the sum to 1.

7. The gridworld uncertain North is ambiguous in the text
The text says the North action is uncertain in the initial starting
position without saying for which player. The figure caption settles it,
the dashed walls appear at both start squares so both players have the
uncertain North there. We first read it wrong and got a stalemate.

8. The gridworld episode end is not described
The paper does not say what happens when a player reaches the goal.
We end the episode with reward 1 for the winner and 0 for the other
and restart from the corners.
It also does not say what the other player receives. We tried the common
payoff where both get 1 when either scores and it does not change the
outcome. In our runs player one converges to East and player two ends
split between North and West, while the paper reports player two moving
North. The game has two Nash equilibria and player two is indifferent
since player one scores first, so the final choice of player two depends
on the run. We read the two policies on mirrored axes like the paper,
Pr(East) for player one at the bottom and Pr(West) for player two on top.

9. Soccer has several unstated details
No reset rule after a goal, no exact start distribution, no length for the
challenger training, no gamma. We use random distinct cells outside the
goals, a random ball owner, 50000 challenger steps and gamma 0.9.
The evaluation protocol we follow is the one written in the text,
continue training for 250000 steps, evaluate every 50000 steps and keep
the worst result.

10. The soccer PHC W bar is our main remaining difference
The paper shows PHC with the small rate collapsing around 4 percent of
games won and PHC with the large rate around 40 percent. Over 50 runs
we get WoLF 36.9, WoLF 2x 37.8, PHC L 34.2 and PHC W 36.5.
The two claims of the paper hold, WoLF beats both PHC versions and
WoLF 2x improves with more training. But our PHC W does not collapse.
A likely explanation is that the paper used a much smaller delta for
PHC W than the one we picked, since the exact proportion of the rates
varied between domains and is not written.
The paper also does not say what happens when the two greedy policies
cycle without scoring, we cap the game at 500 steps and count it lost.

11. The record density of the plots is ours
The paper plots one policy value per step. We record every 10 steps for
the matrix games and every 10 visits of the initial state for the
gridworld. A check in experiments/check_sampling.py shows that one
record per step gives the same curves, so we compare qualitatively only.

12. The MinimaxQ bar of the soccer figure is not reproduced
The paper shows five bars, the first one being MinimaxQ. The paper did
not retrain MinimaxQ either, it took the results from the original paper
of Littman. We did not reimplement MinimaxQ, our figure has four bars,
WoLF, WoLF 2x, PHC L and PHC W.

13. The exact envelope of the trajectories differs
Our figures reproduce the behaviour of the paper but not its exact
envelope. On matching pennies the WoLF transient spike is smaller than
the one of the paper. On rock paper scissors our spiral has more small
loops than the single clean spiral of the paper. Both come from the
unstated exact rates and their decrease, we searched for close values
and documented the search in the experiments folder.

14. Per domain scaling of all the rates
The paper allows the rates to vary between domains, we scale alpha, the
deltas and the decay speed of a whole game by the same factor to slow
the dynamics, see the scaling rule in the experiments folder. Both
algorithms of a comparison always get the same alpha, the same delta
family and the same decay, so no comparison is falsified.

15. Our policy hill climbing uses a constant exploration rate
The exploration of the paper is described as part of the selection and
the paper gives no schedule for it. We keep eps fixed during the whole
run, like the exploration of our homework implementations.
