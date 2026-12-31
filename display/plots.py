"""Plots of the report. Simple matplotlib like the homework."""

import matplotlib.pyplot as plt


def finish(filename):
    """Save the figure when a name is given, then show it."""
    if filename is not None:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()


def plot_probability(histories, labels, title, level=None, action_index=0,
                     save=None, step=10):
    """One curve per agent, probability of one action over time.

    Used for matching pennies Figure 2a. The level line shows the equilibrium.
    One record every step iterations, like the axis of the paper.
    """
    plt.figure()
    for k in range(len(histories)):
        values = [p[action_index] for p in histories[k]]
        xs = [i * step for i in range(len(values))]
        plt.plot(xs, values, label=labels[k])
    if level is not None:
        plt.axhline(level, ls='--', c='k', lw=0.8)
    plt.xlabel("iterations")
    plt.ylabel("probability")
    plt.title(title)
    plt.legend()
    finish(save)


def plot_trajectory(points_list, labels, xlabel, ylabel, title, save=None):
    """Trajectories of policies in a plane of two probabilities.

    Used for rock paper scissors Figure 2b and the gridworld Figure 3a.
    """
    plt.figure()
    for k in range(len(points_list)):
        xs = [p[0] for p in points_list[k]]
        ys = [p[1] for p in points_list[k]]
        plt.plot(xs, ys, label=labels[k])
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    finish(save)


def plot_gridworld(points1, points2, save=None):
    """The gridworld figure 3a of the paper with its mirrored axes.

    Player one is read on the bottom axis, Pr(East), and the left axis,
    Pr(North). Player two is drawn mirrored, so it reads on the top axis,
    Pr(West), and the right axis, Pr(North), which both run reversed
    like in the paper. The dashed lines mark 0.5, the probability of
    the uncertain North.
    """
    fig, ax = plt.subplots()
    ax.plot([p[0] for p in points1], [p[1] for p in points1], label="Player 1")
    # player two drawn mirrored in both coordinates
    ax.plot([1 - p[0] for p in points2], [1 - p[1] for p in points2], "--",
            label="Player 2")
    ax.axvline(0.5, ls=':', c='gray', lw=0.8)
    ax.axhline(0.5, ls=':', c='gray', lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Pr(East) player 1")
    ax.set_ylabel("Pr(North) player 1")
    # top axis for player two, Pr(West) running from 1 on the left to 0
    top = ax.secondary_xaxis('top', functions=(lambda x: 1 - x, lambda x: 1 - x))
    top.set_xlabel("Pr(West) player 2")
    right = ax.secondary_yaxis('right', functions=(lambda y: 1 - y, lambda y: 1 - y))
    right.set_ylabel("Pr(North) player 2")
    ax.legend()
    finish(save)


def plot_simplex(histories, labels, title, save=None):
    """Trajectories of the RPS policies in the rock paper plane.

    The equilibrium of rock paper scissors sits at one third.
    """
    plt.figure()
    for k in range(len(histories)):
        xs = [p[0] for p in histories[k]]
        ys = [p[1] for p in histories[k]]
        plt.plot(xs, ys, label=labels[k])
    plt.axhline(1.0 / 3.0, ls='--', c='k', lw=0.8)
    plt.axvline(1.0 / 3.0, ls='--', c='k', lw=0.8)
    plt.xlabel("Pr(Rock)")
    plt.ylabel("Pr(Paper)")
    plt.title(title)
    plt.legend()
    finish(save)


def plot_bars(win_rates, std_rates, labels, title, save=None):
    """Percent of games won with standard deviation lines.

    Used for the soccer Figure 3b.
    """
    plt.figure()
    plt.bar(range(len(win_rates)), win_rates, yerr=std_rates, capsize=4)
    plt.xticks(range(len(labels)), labels)
    plt.ylabel("% games won")
    plt.title(title)
    finish(save)
