"""
Multi-agent Reinforcement Learning for All-Pay Auction
Two agents learn bidding strategies in an all-pay auction format.
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import seaborn as sns

np.random.seed(42)

class AllPayAuction:
    def __init__(self, n_agents, allocation_rule="max_bid"):
        self.allocation_rule = allocation_rule
        self.n_agents = n_agents

    def allocate_item(self, bids):
        if self.allocation_rule == "max_bid":
            max_bid = np.max(bids)
            winners = np.where(bids == max_bid)[0]
            allocation = np.zeros(self.n_agents)
            allocation[winners] = 1.0 / len(winners)

            return allocation

        elif self.allocation_rule == "tullock":
            total_bid = np.sum(bids)

            if total_bid == 0:
                return np.ones(self.n_agents) / self.n_agents

            return bids / total_bid

        else:
            raise ValueError("Unknown allocation rule")

    def compute_rewards(self, bids, valuations, allocation):
        return -bids + valuations * allocation


class ValueDistribution:
    def __init__(self, dist_type="uniform", mean=0.5, std=0.2, alpha=0.5, beta=0.5):
        self.dist_type = dist_type
        self.mean = mean
        self.std = std
        self.alpha = alpha
        self.beta = beta

    def _sample_truncated_gaussian(self, n):
        samples = []
        while len(samples) < n:
            draw = np.random.normal(self.mean, self.std, n)
            valid = draw[(draw >= 0) & (draw <= 1)]
            samples.extend(valid.tolist())
        return np.array(samples[:n])

    def _sample_beta_squared(self, n):
        x = np.random.beta(self.alpha, self.beta, n)
        return x ** 2

    def sample(self, n_samples=1):
        if self.dist_type == "uniform":
            return np.random.uniform(0, 1, n_samples)
        elif self.dist_type == "gaussian":
            return self._sample_truncated_gaussian(n_samples)
        elif self.dist_type == "beta_squared":
            return self._sample_beta_squared(n_samples)
        else:
            raise ValueError("Unknown distribution")


class QLearningAgent:
    def __init__(
        self,
        n_valuations=11,
        n_actions=101,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=0.1,
    ):

        self.n_valuations = n_valuations
        self.n_actions = n_actions
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon

        self.Q = defaultdict(lambda: np.zeros(n_actions))
        self.visit_counts = defaultdict(lambda: np.zeros(n_actions))

        self.valuations_grid = np.linspace(0, 1, n_valuations)
        self.actions_grid = np.linspace(0, 1, n_actions)

    def discretize_valuation(self, valuation):
        return int(np.round(valuation * (self.n_valuations - 1)))

    def select_action(self, valuation, training=True):
        state = self.discretize_valuation(valuation)

        if training and np.random.random() < self.epsilon:
            action_idx = np.random.randint(0, self.n_actions)
        else:
            action_idx = np.argmax(self.Q[state])

        return self.actions_grid[action_idx], action_idx

    def update_q_value(self, valuation, action_idx, reward):
        state = self.discretize_valuation(valuation)
        current_q = self.Q[state][action_idx]
        new_q = current_q + self.learning_rate * (reward - current_q)
        self.Q[state][action_idx] = new_q
        self.visit_counts[state][action_idx] += 1

    def get_policy_values(self):
        policy_values = np.zeros(self.n_valuations)

        for state in range(self.n_valuations):
            best_action_idx = np.argmax(self.Q[state])
            policy_values[state] = self.actions_grid[best_action_idx]

        return policy_values


class AllPayAuctionTrainer:
    def __init__(
        self,
        n_agents=2,
        allocation_rule="max_bid",
        value_dist="uniform",
        mean=0.5,
        std=0.2,
        alpha=0.5,
        beta=0.5,
    ):

        self.n_agents = n_agents

        self.auction = AllPayAuction(
            n_agents=n_agents,
            allocation_rule=allocation_rule,
        )

        self.value_dist = ValueDistribution(
            value_dist,
            mean,
            std,
            alpha,
            beta,
        )

        self.agents = [QLearningAgent() for _ in range(n_agents)]
        self.episode_rewards = [[] for _ in range(n_agents)]
        self.episode_bids = [[] for _ in range(n_agents)]

    def run_episode(self, training=True):
        valuations = self.value_dist.sample(self.n_agents)

        bids = np.zeros(self.n_agents)
        action_indices = np.zeros(self.n_agents, dtype=int)

        for i, agent in enumerate(self.agents):
            bid, idx = agent.select_action(valuations[i], training)
            bids[i] = bid
            action_indices[i] = idx

        allocation = self.auction.allocate_item(bids)

        rewards = self.auction.compute_rewards(bids, valuations, allocation)

        if training:
            for i, agent in enumerate(self.agents):
                agent.update_q_value(
                    valuations[i],
                    action_indices[i],
                    rewards[i],
                )

        for i in range(self.n_agents):
            self.episode_rewards[i].append(rewards[i])
            self.episode_bids[i].append(bids[i])

        return valuations, bids, rewards

    def train(self, n_episodes=10000, eval_interval=1000):
        print(f"Training for {n_episodes} episodes")

        for episode in range(n_episodes):
            self.run_episode(True)

            if (episode + 1) % eval_interval == 0:
                avg_reward = np.mean(
                    self.episode_rewards[0][-eval_interval:]
                )

                print(
                    f"Episode {episode+1}/{n_episodes}, avg reward {avg_reward:.4f}"
                )

    def get_agent_policies(self):
        return [agent.get_policy_values() for agent in self.agents]


def plot_policies(trainer, save_path=None):
    policies = trainer.get_agent_policies()
    fig, axes = plt.subplots(1, len(policies), figsize=(12, 4))
    dist_name = trainer.value_dist.dist_type.capitalize()

    if len(policies) == 1:
        axes = [axes]

    for i, (ax, policy) in enumerate(zip(axes, policies)):
        valuations = trainer.agents[i].valuations_grid
        ax.plot(valuations, policy, linewidth=2, label="Learned")
        ax.plot(
            valuations,
            valuations,
            "--",
            label="Truthful",
        )

        ax.set_xlabel("Valuation")
        ax.set_ylabel("Bid")
        ax.set_title(f"Agent {i}")

        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

        ax.grid(True)
        ax.legend()

    fig.suptitle(
        f"Learned Bidding Policies ({dist_name} Valuations)",
        fontsize=14,
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()


def plot_uniform_theoretical(trainer, save_path=None):
    policies = trainer.get_agent_policies()
    fig, axes = plt.subplots(1, len(policies), figsize=(12, 4))
    dist_name = trainer.value_dist.dist_type.capitalize()

    if len(policies) == 1:
        axes = [axes]

    for i, (ax, policy) in enumerate(zip(axes, policies)):
        valuations = trainer.agents[i].valuations_grid
        theoretical = valuations ** 2 / 2
        ax.plot(valuations, policy, linewidth=2, label="Learned")
        ax.plot(
            valuations,
            theoretical,
            "--",
            linewidth=2,
            label=r"Theory $v^2/2$",
        )

        ax.set_xlabel("Valuation")
        ax.set_ylabel("Bid")
        ax.set_title(f"Agent {i}")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.grid(True)
        ax.legend()

    fig.suptitle(
        f"Learned vs Theoretical Bidding ({dist_name} Valuations)",
        fontsize=14,
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()

def plot_q_values(trainer, agent_idx=0, save_path=None):
    agent = trainer.agents[agent_idx]
    q_matrix = np.zeros((agent.n_valuations, agent.n_actions))

    for state in range(agent.n_valuations):
        q_matrix[state] = agent.Q[state]

    plt.figure(figsize=(10, 5))
    sns.heatmap(q_matrix, cmap="RdYlGn")

    plt.xlabel("Action (Bid)")
    plt.ylabel("Valuation")
    plt.title(f"Agent {agent_idx} Q-values")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()

def evaluate_welfare(trainer, n_samples=50000):
    welfare = 0

    for _ in range(n_samples):
        vals = trainer.value_dist.sample(trainer.n_agents)
        bids = []

        for i, agent in enumerate(trainer.agents):
            bid, _ = agent.select_action(vals[i], training=False)
            bids.append(bid)

        bids = np.array(bids)
        alloc = trainer.auction.allocate_item(bids)
        rewards = trainer.auction.compute_rewards(bids, vals, alloc)
        welfare += np.sum(rewards)

    return welfare / n_samples

def welfare_vs_variance(save_path=None):
    alphas = np.linspace(0.05, 0.5, 10)
    empirical = []
    theoretical = []
    std_vals = []

    for alpha in alphas:
        print(f"\nRunning alpha = beta = {alpha:.3f}")
        trainer = AllPayAuctionTrainer(
            n_agents=2,
            allocation_rule="tullock",
            value_dist="beta_squared",
            alpha=alpha,
            beta=alpha,
        )

        trainer.train(1_000_000, eval_interval=100_000)
        w = evaluate_welfare(trainer)
        empirical.append(w)
        bound = 2 * (1 / (4 * (2 * alpha + 1)) - 1 / 8)
        theoretical.append(bound)
        std = np.sqrt(1 / (4 * (2 * alpha + 1)))
        std_vals.append(std)

    plt.figure(figsize=(7, 5))
    plt.plot(std_vals, empirical, linewidth=2, label="RL Welfare")
    plt.plot(std_vals, theoretical, "--", linewidth=2, label="Lower Bound")
    plt.xlabel(r"$\sigma_{\sqrt{F}}$")
    plt.ylabel("Total Welfare")
    plt.title(
        r"Total Welfare vs $\sigma_{\sqrt{F}}$ ($\sqrt{F} \sim$ Beta$(\alpha,\alpha)$)"
    )
    plt.grid(True)
    plt.legend()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()

def welfare_vs_n(max_n=10, save_path=None):
    n_values = list(range(2, max_n + 1))
    welfare_max = []
    welfare_tullock = []

    for n in n_values:
        print(f"\nRunning experiment with n = {n}")

        trainer_max = AllPayAuctionTrainer(
            n_agents=n,
            allocation_rule="max_bid",
            value_dist="uniform",
        )

        trainer_max.train(10_000_000, eval_interval=1_000_000)
        welfare_max.append(evaluate_welfare(trainer_max))

        trainer_tullock = AllPayAuctionTrainer(
            n_agents=n,
            allocation_rule="tullock",
            value_dist="uniform",
        )

        trainer_tullock.train(10_000_000, eval_interval=1_000_000)
        welfare_tullock.append(evaluate_welfare(trainer_tullock))

    plt.figure(figsize=(7, 5))
    plt.plot(n_values, welfare_max, marker="o", linewidth=2, label="Maximum Bid")
    plt.plot(n_values, welfare_tullock, marker="o", linewidth=2, label="Tullock")
    plt.xlabel("Number of Firms (n)")
    plt.ylabel("Total Welfare")
    plt.title(f"Welfare vs Number of Firms (n ≤ {max_n})")
    plt.grid(True)
    plt.legend()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()


def main():
    gaussian_trainer = AllPayAuctionTrainer(
        n_agents=2,
        allocation_rule="tullock",
        value_dist="gaussian",
    )

    gaussian_trainer.train(1_000_000, eval_interval=100_000)

    plot_policies(
        gaussian_trainer,
        save_path="learned_policies_gaussian.png",
    )

    plot_q_values(
        gaussian_trainer,
        0,
        save_path="q_values_agent_0_gaussian.png",
    )

    plot_q_values(
        gaussian_trainer,
        1,
        save_path="q_values_agent_1_gaussian.png",
    )

    uniform_trainer = AllPayAuctionTrainer(
        n_agents=2,
        allocation_rule="tullock",
        value_dist="uniform",
    )

    uniform_trainer.train(1_000_000, eval_interval=100_000)

    plot_uniform_theoretical(
        uniform_trainer,
        save_path="learned_policies_uniform.png",
    )

    plot_q_values(
        uniform_trainer,
        0,
        save_path="q_values_agent_0_uniform.png",
    )

    plot_q_values(
        uniform_trainer,
        1,
        save_path="q_values_agent_1_uniform.png",
    )

    welfare_vs_variance(
        save_path="welfare_bound_beta.png",
    )

    welfare_vs_n(
        10,
        save_path="asy_welfare.png",
    )

if __name__ == "__main__":
    main()