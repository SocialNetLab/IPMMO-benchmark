import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from src.problems.OD import ODProblem, calculate_mean_and_ci
from src.nets.nets import create_network

data_dir = os.path.join(project_root, 'data', 'csv')
output_dir = os.path.join(os.path.dirname(__file__), 'output')



print("Starting OD experiment...")

# Experiment parameter setup
simulations = 5  # Number of simulations per experiment
random_state = None
assign_network_type = 'RG'  # Using regular graph for strategy comparison
assign_model_type = 'degroot'  # Using DeGroot model
max_steps = 35  # Number of interaction steps

# Network file paths
network_files = {
    'RG': os.path.join(data_dir, 'RG_network_100.csv'),
    'BA': os.path.join(data_dir, 'BA_network_100.csv'),
    'ER': os.path.join(data_dir, 'ER_network_100.csv'),
    'WS': os.path.join(data_dir, 'WS_network_100.csv')
}

# Strategy name list
strategies = [
    'Opinion Injection',
    'Differential Weight',
    'Extreme Opinion Buffering',
    'Interaction Range Limiting',
    'Diversity Threshold Feedback',
    'Natural Evolution',
    'Random Perturbation'
]

# ---------------------------------------
# Dimension 1: Comparison of Different Diversity Regulation Strategies
# ---------------------------------------
print("\nDimension 1: Comparison of Different Diversity Regulation Strategies")

graph1 = create_network('real', file_path=network_files[assign_network_type])
# Initialize data structure
strategy_entropy_data = {}
for strategy_name in strategies:
    strategy_entropy_data[strategy_name] = {}
    for step in range(max_steps + 1):
        strategy_entropy_data[strategy_name][step] = []

print(f"Executing strategy comparison experiments on {assign_network_type} network...")
for strategy_name in strategies:
        for repeat in range(simulations):
            rng = np.random.default_rng(random_state)
            initial_opinions = rng.uniform(-1, 1, graph1.number_of_nodes())

            algorithm = ODProblem.get_algorithm_for_strategy(strategy_name)
            k = 0 if algorithm == 'none' else 5

            strategy_params = {
                'opinion_threshold': 0.5,
                'extreme_opinion_base': 0.7,
                'extreme_opinion_random': 0.3,
                'opinion_boost': 0.2
            }
            od_problem = ODProblem(algorithm=algorithm, k=k, strategy_params=strategy_params)

            result = od_problem.solve(
                G=graph1,
                initial_opinions=initial_opinions,
                model_type=assign_model_type,
                n_steps=max_steps,
                alpha_self=0.3
            )

            for step, diversity_metrics in enumerate(result['diversity_history']):
                if step <= max_steps:
                    entropy_value = diversity_metrics['entropy']
                    entropy_value = max(0, entropy_value)
                    normalized_entropy = min(1.0, entropy_value / 4.32)
                    strategy_entropy_data[strategy_name][step].append(normalized_entropy)

strategy_mean_entropy = {}
strategy_ci_lower = {}
strategy_ci_upper = {}

for strategy_name in strategies:
    strategy_mean_entropy[strategy_name] = []
    strategy_ci_lower[strategy_name] = []
    strategy_ci_upper[strategy_name] = []
    
    for step in range(max_steps + 1):
        if step in strategy_entropy_data[strategy_name] and len(strategy_entropy_data[strategy_name][step]) > 0:
            data = strategy_entropy_data[strategy_name][step]
            mean = np.mean(data)
            sem = stats.sem(data)
            ci = sem * stats.t.ppf((1 + 0.95) / 2, len(data) - 1)
            
            strategy_mean_entropy[strategy_name].append(mean)
            strategy_ci_lower[strategy_name].append(mean - ci)
            strategy_ci_upper[strategy_name].append(mean + ci)
        else:
            strategy_mean_entropy[strategy_name].append(0)
            strategy_ci_lower[strategy_name].append(0)
            strategy_ci_upper[strategy_name].append(0)

# ----------------------
# Visualization - Line chart for strategy comparison experiments
# ----------------------
print("\nGenerating line chart for strategy comparison experiments...")

figsize_single = (3, 1.2)
colors = ['blue', 'red', 'green', 'orange', 'purple', 'gray', 'brown']
markers = ['o', 's', '^', 'D', 'x', '*', '+']
linestyles = ['-', '--', '-.', ':', '-', '--', '-.']
for i, strategy_name in enumerate(strategies):
    steps = range(max_steps + 1)
    plt.plot(steps, strategy_mean_entropy[strategy_name], 
             color=colors[i], marker=markers[i], linestyle=linestyles[i], 
             markersize=3, label=strategy_name)

    plt.fill_between(steps, 
                     strategy_ci_lower[strategy_name], 
                     strategy_ci_upper[strategy_name], 
                     color=colors[i], alpha=0.1)
plt.xlabel('Interaction Steps', fontsize=18)
plt.ylabel('Opinion Entropy', fontsize=18)
plt.title('Diversity vs. Interaction Steps', fontsize=18)
plt.xticks([0, max_steps//2, max_steps], fontsize=18)
plt.yticks(fontsize=18)
plt.legend(fontsize=16)
plt.grid(True, linestyle='--', alpha=0.7)
output_file1_1 = os.path.join(output_dir, 'od_strategy_comparison.svg')
plt.savefig(output_file1_1, dpi=300, bbox_inches='tight')
print(f"Dimension 1 line chart saved to: {output_file1_1}")
plt.clf()



# ---------------------------------------
# Dimension 2: Strategy Performance Under Different Network/Opinion Features
# ---------------------------------------
print("\nDimension 2: Strategy Performance Under Different Network/Opinion Features")

# Opinion distribution type list
opinion_distributions = ['Polarized', 'Low Diversity', 'Multimodal']

# Network topology comparison
network_entropy_data = {}
for net_type in network_files.keys():
    network_entropy_data[net_type] = {}
    for step in range(max_steps + 1):
        network_entropy_data[net_type][step] = []

# Initial opinion distribution comparison
distribution_types = opinion_distributions
distribution_entropy_data = {}
for dist_type in distribution_types:
    distribution_entropy_data[dist_type] = {}
    for step in range(max_steps + 1):
        distribution_entropy_data[dist_type][step] = []

# Interaction preference comparison
preference_types = ['Homophilic', 'Heterophilic', 'Neutral']
preference_entropy_data = {}
for pref_type in preference_types:
    preference_entropy_data[pref_type] = {}
    for step in range(max_steps + 1):
        preference_entropy_data[pref_type][step] = []

print("Executing network topology comparison experiments...")
for net_type in network_files.keys():
    print(f"Network type: {net_type}")
    G = create_network('real', file_path=network_files[net_type])
    
    for repeat in range(simulations):
        rng = np.random.default_rng(random_state)
        initial_opinions = rng.uniform(-1, 1, G.number_of_nodes())

        strategy_params = {
            'opinion_threshold': 0.5,
            'extreme_opinion_base': 0.7,
            'extreme_opinion_random': 0.3,
            'opinion_boost': 0.2
        }
        od_problem = ODProblem(algorithm='degree', k=5, strategy_params=strategy_params)

        result = od_problem.solve(
            G=G,
            initial_opinions=initial_opinions,
            model_type=assign_model_type,
            n_steps=max_steps,
            alpha_self=0.3
        )

        for step, diversity_metrics in enumerate(result['diversity_history']):
            if step <= max_steps:
                entropy_value = diversity_metrics['entropy']
                entropy_value = max(0, entropy_value)
                normalized_entropy = min(1.0, entropy_value / 4.32)
                network_entropy_data[net_type][step].append(normalized_entropy)

print("Executing initial opinion distribution comparison experiments...")
graph_dist = create_network('real', file_path=network_files[assign_network_type])
for dist_type in distribution_types:
        for repeat in range(simulations):
            od_problem = ODProblem()

            initial_opinions = od_problem.generate_opinion_distribution(dist_type, graph_dist.number_of_nodes(), seed=repeat)

            result = od_problem.solve(
                G=graph_dist,
                initial_opinions=initial_opinions,
                model_type=assign_model_type,
                n_steps=max_steps,
                alpha_self=0.3
            )

            for step, diversity_metrics in enumerate(result['diversity_history']):
                if step <= max_steps:
                    entropy_value = diversity_metrics['entropy']
                    entropy_value = max(0, entropy_value)
                    normalized_entropy = min(1.0, entropy_value / 4.32)
                    distribution_entropy_data[dist_type][step].append(normalized_entropy)

network_mean_entropy, network_ci_lower, network_ci_upper = calculate_mean_and_ci(network_entropy_data, max_steps)
distribution_mean_entropy, distribution_ci_lower, distribution_ci_upper = calculate_mean_and_ci(distribution_entropy_data, max_steps)


# ----------------------
# Visualization: Network topology comparison chart
# ----------------------
print("\nGenerating network topology comparison chart...")
print("Network topology data:")
for net_type in network_files.keys():
    print(f"{net_type}:")
    for step in range(0, max_steps + 1, 5):
        print(f"Step {step}: {network_mean_entropy[net_type][step]:.4f} ± {network_ci_upper[net_type][step] - network_mean_entropy[net_type][step]:.4f}")

colors = ['red', 'blue', 'green', 'purple']
for i, net_type in enumerate(network_files.keys()):
    steps = range(max_steps + 1)
    plt.plot(steps, network_mean_entropy[net_type], 
             color=colors[i], marker='o', linestyle='-', 
             markersize=3, label=net_type)
    plt.fill_between(steps, 
                    network_ci_lower[net_type], 
                    network_ci_upper[net_type], 
                    color=colors[i], alpha=0.1)
plt.xlabel('Interaction Steps', fontsize=18)
plt.ylabel('Opinion Entropy', fontsize=18)
plt.title('Network Topology', fontsize=18)
plt.xticks([0, max_steps//2, max_steps], fontsize=18)
plt.yticks(fontsize=18)
plt.legend(fontsize=16)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
output_file_2 = os.path.join(output_dir, 'od_feature_network.svg')
plt.savefig(output_file_2, dpi=300, bbox_inches='tight')
print(f"Network topology comparison chart saved to: {output_file_2}")
plt.close()


# ----------------------
# Visualization: Initial opinion distribution comparison chart
# ----------------------
print("\nGenerating initial opinion distribution comparison chart...")
print("Initial opinion distribution data:")
for dist_type in distribution_types:
    print(f"{dist_type}:")
    for step in range(0, max_steps + 1, 5):
        print(f"Step {step}: {distribution_mean_entropy[dist_type][step]:.4f} ± {distribution_ci_upper[dist_type][step] - distribution_mean_entropy[dist_type][step]:.4f}")
colors = ['purple', 'orange', 'brown', 'red', 'blue', 'green', 'pink', 'gray', 'cyan', 'magenta']
for i, dist_type in enumerate(distribution_types):
    steps = range(max_steps + 1)
    plt.plot(steps, distribution_mean_entropy[dist_type], 
             color=colors[i % len(colors)], marker='s', linestyle='--', 
             markersize=3, label=dist_type)
    plt.fill_between(steps, 
                    distribution_ci_lower[dist_type], 
                    distribution_ci_upper[dist_type], 
                    color=colors[i % len(colors)], alpha=0.1)
plt.xlabel('Interaction Steps', fontsize=18)
plt.ylabel('Opinion Entropy', fontsize=18)
plt.title('Initial Opinion Distribution', fontsize=18)
plt.xticks([0, max_steps//2, max_steps], fontsize=18)
plt.yticks([0, 0.5, 1.0], fontsize=18)
plt.legend(fontsize=16)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
output_file_3 = os.path.join(output_dir, 'od_feature_distribution.svg')
plt.savefig(output_file_3, dpi=300, bbox_inches='tight')
print(f"Initial opinion distribution comparison chart saved to: {output_file_3}")
plt.close()


print("\nOD execution completed!")
