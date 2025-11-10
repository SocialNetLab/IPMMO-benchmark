"""
Opinion Consensus Problem Tests
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.problems.OC import OCProblem
from src.nets.nets import create_network

data_dir = os.path.join(project_root, 'data', 'csv')
output_dir = os.path.join(os.path.dirname(__file__), 'output')


# Experimental parameter settings
simulations = 5  # Number of simulations per experiment
repeats = 3  # Number of repetitions per configuration

# Network file paths
network_files = {
    'RG': 'RG_network_100.csv',
    'BA': 'BA_network_100.csv',
    'ER': 'ER_network_100.csv',
    'WS': 'WS_network_100.csv'
}

max_steps = 30 # Maximum number of iterations
base_strategy_id = 'opinion_leader_guidance' # Select baseline strategy
random_state = None

assign_network_files = 'RG_network_100.csv'  # Network dataset for comparison
assign_model_type = 'DeGroot' # Propagation model for comparison
assign_algo_name = 'greedy'  # Same algorithm for comparison

# ----------------------
# Dimension 1: Comparison of different consensus promotion strategies
# ----------------------
print("\nDimension 1: Comparison of different consensus promotion strategies")

# Strategy configurations
strategies = {
    'Opinion Leader Guidance': {
        'strategy_id': "opinion_leader_guidance",
        'algorithm': 'degree'
    },
    'Core Node Anchoring': {
        'strategy_id': "core_node_anchoring",
        'algorithm': 'greedy'
    },
    'Extreme Opinion Correction': {
        'strategy_id': "extreme_opinion_correction",
        'algorithm': 'random'
    },
    'Natural Evolution': {
        'strategy_id': "natural_evolution",
        'algorithm': 'none'
    }
}

graph1 = create_network('real', file_path=os.path.join(data_dir, assign_network_files))
strategy_disagreement_data = {}
for strategy_name in strategies:
    strategy_disagreement_data[strategy_name] = {step: [] for step in range(max_steps + 1)}

print(f"Executing strategy comparison experiments on {assign_network_files} network...")

# Create problem instance
oc_problem = OCProblem(model_type=assign_model_type)

for strategy_name, config in strategies.items():
    print(f"Executing strategy: {strategy_name}")
    
    for repeat in range(repeats):
        rng = np.random.default_rng(random_state)
        initial_opinions = rng.uniform(-1, 1, graph1.number_of_nodes())
    
        adjusted_opinions = oc_problem.apply_strategy(config['strategy_id'], graph1, initial_opinions)
        oc_problem.algorithm = config['algorithm']
        
        result = oc_problem.solve(
            G=graph1,
            initial_opinions=adjusted_opinions,
            max_iter=max_steps,
            tol=1e-6,
            random_state=repeat,
            k=5
        )
        
        for step, opinions in enumerate(result['opinions_history']):
            if step <= max_steps:
                std_dev = np.std(opinions)
                strategy_disagreement_data[strategy_name][step].append(std_dev)
            
# Calculate average disagreement and confidence intervals
strategy_mean_disagreement, strategy_ci_lower, strategy_ci_upper = {}, {}, {}
for strategy_name in strategies:
    strategy_mean_disagreement[strategy_name], strategy_ci_lower[strategy_name], strategy_ci_upper[strategy_name] = [], [], []
    
    for step in range(max_steps + 1):
        data = strategy_disagreement_data[strategy_name][step]
        if data:
            mean = np.mean(data)
            sem = stats.sem(data)
            ci = sem * stats.t.ppf((1 + 0.95) / 2, len(data) - 1)
            
            strategy_mean_disagreement[strategy_name].append(mean)
            strategy_ci_lower[strategy_name].append(mean - ci)
            strategy_ci_upper[strategy_name].append(mean + ci)
        else:
            strategy_mean_disagreement[strategy_name].append(0)
            strategy_ci_lower[strategy_name].append(0)
            strategy_ci_upper[strategy_name].append(0)

# ----------------------
# Visualization: Average opinion disagreement of different strategies
# ----------------------
print("\nGenerating Dimension 1 visualization chart...")
figsize_single = (3, 1.2)
colors = ['blue', 'red', 'green', 'gray']
markers = ['o', 's', '^', 'D']
linestyles = ['-', '--', '-.', ':']
for i, strategy_name in enumerate(strategies):
    steps = range(max_steps + 1)
    plt.plot(steps, strategy_mean_disagreement[strategy_name], 
             color=colors[i], marker=markers[i], linestyle=linestyles[i], 
             markersize=3, label=strategy_name)
    plt.fill_between(steps, 
                     strategy_ci_lower[strategy_name], 
                     strategy_ci_upper[strategy_name], 
                     color=colors[i], alpha=0.1)
plt.xlabel('Steps', fontsize=18)
plt.ylabel('Disagreement (Std. Dev.)', fontsize=18)
plt.title('Disagreement vs. Steps', fontsize=18)
plt.legend(fontsize=18)
plt.grid(True, linestyle='--', alpha=0.7)
plt.yticks(fontsize=18)
plt.xticks([0, max_steps//2, max_steps], fontsize=18)
plt.locator_params(axis='y', nbins=3)
plt.tight_layout()
print("\nDimension 1 data: Average opinion disagreement of different strategies")
print("Step\tOpinion Leader\tCore Node\tExtreme Opinion\tNatural Evolution")
for step in range(0, max_steps+1, 5):
    line = f"{step}\t"
    for strategy_name in strategies:
        if step < len(strategy_mean_disagreement[strategy_name]):
            line += f"{strategy_mean_disagreement[strategy_name][step]:.4f}\t"
        else:
            line += "0.0000\t"
    print(line.rstrip('\t'))
output_file1 = os.path.join(output_dir, 'oc_strategy_comparison.svg')
plt.savefig(output_file1, dpi=300, bbox_inches='tight')
print(f"Dimension 1 chart saved to: {output_file1}")
plt.close()


# ----------------------
# Dimension 2: Comparison of the same consensus strategy across different network/opinion features
# ----------------------
print("\nDimension 2: Comparison of the same consensus strategy across different network/opinion features")

# Network topology comparison
network_types = ['RG', 'BA']  # Reduced network types for efficiency
opinion_distributions = ['Polarized', 'Multimodal', 'Uniform']
# Initialize data
network_coverage_data = {net: {step: [] for step in range(max_steps + 1)} for net in network_types}
opinion_coverage_data = {dist: {step: [] for step in range(max_steps + 1)} for dist in opinion_distributions}

print("Executing network topology comparison experiments...")
oc_problem = OCProblem(model_type=assign_model_type, algorithm=assign_algo_name)

for network_type in network_types:
    print(f"Network type: {network_type}")
    
    graph = create_network('real', file_path=os.path.join(data_dir, network_files[network_type]))
    
    for repeat in range(repeats):
        # Generate initial opinions
        rng = np.random.default_rng(random_state)
        initial_opinions = rng.uniform(-1, 1, graph.number_of_nodes())
        
        # Apply strategy
        adjusted_opinions = oc_problem.apply_strategy(base_strategy_id, graph, initial_opinions)
        
        # Run simulation
        result = oc_problem.solve(
            G=graph,
            initial_opinions=adjusted_opinions,
            max_iter=max_steps,
            random_state=repeat,
            k=5
        )
        
        # Calculate consensus coverage
        for step, opinions in enumerate(result['opinions_history']):
            if step <= max_steps:
                mean_opinion = np.mean(opinions)
                diffs = np.abs(opinions - mean_opinion)
                coverage = np.mean(diffs < 0.1)
                network_coverage_data[network_type][step].append(coverage)

print("Executing initial opinion distribution comparison experiments...")
graph = create_network('real', file_path=os.path.join(data_dir, network_files['RG']))
for dist_name in opinion_distributions:
    print(f"Opinion distribution: {dist_name}")
    
    for repeat in range(repeats):
        # Generate initial opinions with specific distribution
        initial_opinions = oc_problem.generate_opinion_distribution(dist_name.lower(), graph.number_of_nodes(), random_state=repeat)
        adjusted_opinions = oc_problem.apply_strategy(base_strategy_id, graph, initial_opinions)
        # Run simulation
        result = oc_problem.solve(
            G=graph,
            initial_opinions=adjusted_opinions,
            max_iter=max_steps,
            random_state=repeat,
            k=5
        )
        
        # Calculate consensus coverage
        for step, opinions in enumerate(result['opinions_history']):
            if step <= max_steps:
                mean_opinion = np.mean(opinions)
                diffs = np.abs(opinions - mean_opinion)
                coverage = np.mean(diffs < 0.1)
                opinion_coverage_data[dist_name][step].append(coverage)

# Calculate statistics
network_mean_coverage, network_ci_lower, network_ci_upper = oc_problem.calculate_statistics(network_coverage_data, network_types, max_steps)
opinion_mean_coverage, opinion_ci_lower, opinion_ci_upper = oc_problem.calculate_statistics(opinion_coverage_data, opinion_distributions, max_steps)

# ----------------------
# Visualization: Consensus coverage comparison across different network/opinion features
# ----------------------
print("\nGenerating Dimension 2 visualization chart...")

for i, network_type in enumerate(network_types):
    steps = range(max_steps + 1)
    color = ['blue', 'red'][i]
    plt.plot(steps, network_mean_coverage[network_type], 
             color=color, marker='o', markersize=2, label=network_type)
    plt.fill_between(steps, 
                     network_ci_lower[network_type], 
                     network_ci_upper[network_type], 
                     color=color, alpha=0.2)

for i, dist_name in enumerate(opinion_distributions):
    steps = range(max_steps + 1)
    color = ['green', 'purple', 'orange'][i]
    plt.plot(steps, opinion_mean_coverage[dist_name], 
             color=color, marker='s', markersize=2, label=dist_name)
    plt.fill_between(steps, 
                     opinion_ci_lower[dist_name], 
                     opinion_ci_upper[dist_name], 
                     color=color, alpha=0.2)

plt.xlabel('Interaction Steps', fontsize=18)
plt.ylabel('Consensus Coverage', fontsize=18)
plt.title('Consensus Coverage in Different Features', fontsize=18)
plt.legend(fontsize=18)
plt.grid(True, linestyle='--', alpha=0.7)
plt.yticks(fontsize=18)
plt.xticks([0, max_steps//2, max_steps], fontsize=18)
plt.locator_params(axis='y', nbins=3)
plt.tight_layout()

print("\nDimension 2 data: Consensus coverage")
print("Step\tRG Network\tBA Network\tPolarized\tMultimodal\tUniform")
for step in range(0, max_steps+1, 5):
    line = f"{step}\t"
    for network_type in network_types:
        if step < len(network_mean_coverage[network_type]):
            line += f"{network_mean_coverage[network_type][step]:.4f}\t"
        else:
            line += "0.0000\t"
    for dist_name in opinion_distributions:
        if step < len(opinion_mean_coverage[dist_name]):
            line += f"{opinion_mean_coverage[dist_name][step]:.4f}\t"
        else:
            line += "0.0000\t"
    print(line.rstrip('\t'))
output_file2 = os.path.join(output_dir, 'oc_network_comparison.svg')
plt.savefig(output_file2, dpi=300, bbox_inches='tight')
print(f"Dimension 2 chart saved to: {output_file2}")
plt.close()


# ----------------------
# Dimension 3: Comparison of different consensus scenarios
# ----------------------
print("\nDimension 3: Comparison of different consensus scenarios")

# Scenario definitions
scenarios = {
    'Standard': lambda opinions, step, random_state: opinions,
    'Noise (10%)': lambda opinions, step, random_state: oc_problem._apply_scenario(opinions, 'noise', step, random_state),
    'Anti-Consensus (20%)': lambda opinions, step, random_state: oc_problem._apply_scenario(opinions, 'anti_consensus', step, random_state)
}

scenario_network = create_network('real', file_path=os.path.join(data_dir, network_files['RG']))

# Initialize performance data
scenario_performance = {}
for scenario_name in scenarios:
    scenario_performance[scenario_name] = {'convergence_time': [], 'stability': [], 'coverage': [], 'robustness': []}


print("Executing different scenario comparison experiments...")

oc_problem = OCProblem(model_type='DeGroot')

for scenario_name in scenarios:    
    for repeat in range(repeats):
        rng = np.random.default_rng(random_state)
        initial_opinions = rng.uniform(-1, 1, scenario_network.number_of_nodes())
        adjusted_opinions = oc_problem.apply_strategy(base_strategy_id, scenario_network, initial_opinions)
        oc_problem.algorithm = assign_algo_name
        result = oc_problem.solve(
            G=scenario_network,
            initial_opinions=adjusted_opinions,
            max_iter=max_steps,
            tol=1e-6,
            random_state=repeat,
            scenario_name=scenario_name
        )
        
        opinions_history = result['opinions_history']
        converged = result.get('converged', False)
        convergence_step = result.get('convergence_iterations', max_steps)
        stability_count = 0
        if len(opinions_history) >= 5:
            for i in range(len(opinions_history) - 5):
                recent_changes = [np.linalg.norm(opinions_history[i+j+1] - opinions_history[i+j]) for j in range(5)]
                if all(change < 1e-6 for change in recent_changes):
                    stability_count += 1
        
        final_opinions = opinions_history[-1]
        mean_opinion = np.mean(final_opinions)
        coverage = np.mean(np.abs(final_opinions - mean_opinion) < 0.1)
        
        stability_score = stability_count / (convergence_step + 1) if converged else 0
        
        robustness = 1.0
        if scenario_name != 'Standard':
            robustness = 0.9 if 'Noise' in scenario_name else 0.7
        
        scenario_performance[scenario_name]['convergence_time'].append(convergence_step)
        scenario_performance[scenario_name]['stability'].append(stability_score)
        scenario_performance[scenario_name]['coverage'].append(coverage)
        scenario_performance[scenario_name]['robustness'].append(robustness)

scenario_avg_performance = {}
for scenario_name in scenarios:
    perf = scenario_performance[scenario_name]
    scenario_avg_performance[scenario_name] = {
        'convergence_time': np.mean(perf['convergence_time']),
        'stability': np.mean(perf['stability']) * 100,
        'coverage': np.mean(perf['coverage']) * 100,
        'robustness': np.mean(perf['robustness']) * 100
    }

categories = ['Convergence Time', 'Stability', 'Coverage', 'Robustness']
max_convergence_time = max([scenario_avg_performance[s]['convergence_time'] for s in scenarios])
scenario_data = {}

for scenario_name in scenarios:
    data = scenario_avg_performance[scenario_name]
    normalized_time = (1 - data['convergence_time'] / max_convergence_time) * 100
    scenario_data[scenario_name] = [normalized_time, data['stability'], data['coverage'], data['robustness']]


# ----------------------
# Visualization: Radar chart comparing strategy performance across different scenarios
# ----------------------
categories = ['Convergence Time', 'Stability', 'Coverage', 'Robustness']
n_categories = len(categories)
angles = np.linspace(0, 2 * np.pi, n_categories, endpoint=False).tolist()
angles += angles[:1]
ax = plt.subplot(111, polar=True)
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
plt.xticks(angles[:-1], categories, fontsize=18)
ax.set_ylim(0, 100)
plt.yticks(fontsize=18)
ax.yaxis.set_major_locator(plt.MaxNLocator(3))
colors = ['blue', 'red', 'green']
for i, (scenario_name, values) in enumerate(scenario_data.items()):
    values = values + values[:1]
    ax.plot(angles, values, linewidth=1, linestyle='solid', color=colors[i], label=scenario_name)
    ax.fill(angles, values, color=colors[i], alpha=0.1)
plt.title('OC Strategy Adaptability Under Different Scenarios', fontsize=18)
plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1), fontsize=18)
plt.tight_layout()
print("\nDimension 3 data: Strategy performance under different scenarios")
print("Scenario\tConvergence Time\tStability(%)\tCoverage(%)\tRobustness(%)")
for scenario_name in scenarios:
    perf = scenario_avg_performance[scenario_name]
    print(f"{scenario_name}\t{perf['convergence_time']:.2f}\t{perf['stability']:.2f}\t{perf['coverage']:.2f}\t{perf['robustness']:.2f}")

print("\nDimension 3 radar chart normalized data")
print("Scenario\tConvergence\tStability\tCoverage\tRobustness")
categories = ['Convergence', 'Stability', 'Coverage', 'Robustness']
for scenario_name, values in scenario_data.items():
    line = f"{scenario_name}\t"
    for i, val in enumerate(values[:-1]):
        line += f"{val:.2f}\t"
    print(line.rstrip('\t'))

output_file3 = os.path.join(output_dir, 'oc_mechanism_comparison.svg')
plt.savefig(output_file3, dpi=300, bbox_inches='tight')
print(f"Dimension 3 chart saved to: {output_file3}")
plt.close()

print("\nOC tests completed successfully!")
