"""The learners of the paper. Each one keeps a mixed policy per state."""

import numpy as np


class PHC:
    """Policy hill climbing, Table 1 of the paper."""

    def __init__(self, nb_actions, alpha=0.1, delta=0.1, gamma=0.0, eps=0.1,
                 tau=1000000):
        """Alpha for the Q values, delta for the policy, gamma for the future.

        Epsilon is the exploration of step a, the paper says it is not critical.
        Both rates decrease proportionately to 1 over the visits of the state.
        Tau sets how fast, the exact proportion varied between domains.
        """
        self.nb_actions = nb_actions
        self.alpha = alpha
        self.delta = delta
        self.gamma = gamma
        self.eps = eps
        self.tau = tau
        self.Q = {}         # Q values per state, created on first visit
        self.policy = {}    # mixed policy per state, uniform at the start
        self.counts = {}    # visits per state

    def init_state(self, state):
        """Create the tables of a new state with a uniform policy."""
        self.Q[state] = [0.0] * self.nb_actions
        self.policy[state] = [1.0 / self.nb_actions] * self.nb_actions
        self.counts[state] = 0

    def select(self, state):
        """Pick an action with the current policy of the state, with exploration."""
        if state not in self.policy:
            self.init_state(state)
        if np.random.random() < self.eps:
            # step a of Table 1, exploration on top of the policy
            action = int(np.random.randint(self.nb_actions))
        else:
            p = self.policy[state]
            action = int(np.random.choice(self.nb_actions, p=p))
        self.last_state = state
        self.last_action = action
        return action

    def update(self, state, action, reward, next_state):
        """Q update then policy update, steps b and c of Table 1."""
        if next_state is not None and next_state not in self.Q:
            self.init_state(next_state)
        self.counts[state] += 1
        c = self.counts[state]
        # in all cases the rates decrease proportionately to 1 over C
        rate = self.alpha / (1.0 + c / self.tau)
        delta = self.delta / (1.0 + c / self.tau)
        q = self.Q[state]
        # no bootstrap when the episode is over
        best_next = 0.0
        if next_state is not None:
            best_next = max(self.Q[next_state])
        q[action] = (1.0 - rate) * q[action] \
            + rate * (reward + self.gamma * best_next)
        self.move_policy(state, delta)

    def move_policy(self, state, delta):
        """Step c of Table 1, the best action gains delta.

        Each other action loses delta divided by the number of other actions.
        """
        q = self.Q[state]
        p = self.policy[state]
        best = q.index(max(q))
        p[best] += delta
        for a in range(self.nb_actions):
            if a != best:
                p[a] -= delta / (self.nb_actions - 1)
        # constrain to a legal probability distribution
        total = 0.0
        for a in range(self.nb_actions):
            if p[a] < 0.0:
                p[a] = 0.0
            total += p[a]
        for a in range(self.nb_actions):
            p[a] = p[a] / total


class WoLF(PHC):
    """WoLF policy hill climbing, Table 2 of the paper."""

    def __init__(self, nb_actions, alpha=0.1, delta_win=0.05, delta_loss=0.2,
                 gamma=0.0, eps=0.1, tau=1000000):
        """Two deltas, learn fast when losing and slow when winning."""
        PHC.__init__(self, nb_actions, alpha, delta_win, gamma, eps, tau)
        self.delta_win = delta_win
        self.delta_loss = delta_loss
        self.avg_policy = {}  # running average of the past policies

    def init_state(self, state):
        """Create also the average policy of the new state."""
        PHC.init_state(self, state)
        self.avg_policy[state] = [1.0 / self.nb_actions] * self.nb_actions

    def update(self, state, action, reward, next_state):
        """Q update, average policy update, then policy update, Table 2."""
        if next_state is not None and next_state not in self.Q:
            self.init_state(next_state)
        self.counts[state] += 1
        c = self.counts[state]
        # in all cases the rates decrease proportionately to 1 over C
        rate = self.alpha / (1.0 + c / self.tau)
        q = self.Q[state]
        best_next = 0.0
        if next_state is not None:
            best_next = max(self.Q[next_state])
        q[action] = (1.0 - rate) * q[action] \
            + rate * (reward + self.gamma * best_next)
        # step c of Table 2, running average of the policy
        p = self.policy[state]
        avg = self.avg_policy[state]
        for a in range(self.nb_actions):
            avg[a] = avg[a] + (p[a] - avg[a]) / c
        # step d of Table 2, losing when the current policy does worse
        # than the average one, the text of section 4.2 settles the sign
        value_current = 0.0
        value_avg = 0.0
        for a in range(self.nb_actions):
            value_current += p[a] * q[a]
            value_avg += avg[a] * q[a]
        if value_current < value_avg:
            delta = self.delta_loss / (1.0 + c / self.tau)   # losing, learn fast
        else:
            delta = self.delta_win / (1.0 + c / self.tau)    # winning, learn slow
        self.move_policy(state, delta)


class QLearning:
    """Plain Q learning with states, used as the soccer challenger."""

    def __init__(self, nb_actions, alpha=0.1, gamma=0.9, eps=0.2):
        """Epsilon greedy selection, epsilon can be set to zero to play greedy."""
        self.nb_actions = nb_actions
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.Q = {}

    def init_state(self, state):
        """Create the Q values of a new state."""
        self.Q[state] = [0.0] * self.nb_actions

    def select(self, state):
        """Epsilon greedy over the Q values of the state."""
        if state not in self.Q:
            self.init_state(state)
        if np.random.random() < self.eps:
            return int(np.random.randint(self.nb_actions))
        return int(np.argmax(self.Q[state]))

    def update(self, state, action, reward, next_state):
        """Standard Q update with the next state."""
        if next_state is not None and next_state not in self.Q:
            self.init_state(next_state)
        q = self.Q[state]
        best_next = 0.0
        if next_state is not None:
            best_next = max(self.Q[next_state])
        q[action] = (1.0 - self.alpha) * q[action] \
            + self.alpha * (reward + self.gamma * best_next)
