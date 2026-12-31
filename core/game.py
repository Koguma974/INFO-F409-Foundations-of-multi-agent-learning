"""Interface of a two player stochastic game."""


class Game:
    """Every game follows this contract."""

    def nb_actions(self):
        """Number of actions of each player."""
        pass

    def start(self):
        """Return the state at the beginning of an episode."""
        pass

    def step(self, state, joint):
        """Return the payoffs of the two players and the next state.

        The next state is None when the episode is over.
        A matrix game has no state and never ends so it always returns None.
        """
        pass
