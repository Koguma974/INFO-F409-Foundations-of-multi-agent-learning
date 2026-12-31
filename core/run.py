"""Common experiment loops used by every game."""


def run_self_play(game, agent_maker, nb_steps, record_state=None, record_every=1000):
    """Train two identical agents against each other.

    Record the mixed policy of each agent every record_every steps
    when the state is the recorded one. A matrix game has no state
    so it records at every multiple of record_every.
    Return the two histories.
    """
    agents = [agent_maker() for _ in range(2)]
    state = game.start()
    history1 = []
    history2 = []
    for t in range(nb_steps):
        joint = (int(agents[0].select(state)), int(agents[1].select(state)))
        payoffs, next_state = game.step(state, joint)
        agents[0].update(state, joint[0], payoffs[0], next_state)
        agents[1].update(state, joint[1], payoffs[1], next_state)
        if next_state is None:
            state = game.start()
        else:
            state = next_state
        at_record_state = record_state is None or state == record_state
        if at_record_state and t % record_every == 0:
            history1.append(record_policy(agents[0], state))
            history2.append(record_policy(agents[1], state))
    return history1, history2


def record_policy(agent, state):
    """Return a copy of the mixed policy of the agent for the state."""
    return list(agent.policy[state])
