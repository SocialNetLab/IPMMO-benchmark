import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import numpy as np
import pandas as pd

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)
from src.nets.nets import create_network
from src.problems.PMin import PMinProblem

data_dir = os.path.join(project_root, 'data', 'csv')
output_dir = os.path.join(os.path.dirname(__file__), 'output')
os.makedirs(output_dir, exist_ok=True)

# ----------------------
# Parameter Setup
# ----------------------
network_files = [# Network datasets
    'RG_network_100.csv',
    'BA_network_100.csv',
    'ER_network_100.csv',
    'WS_network_100.csv'
]

simulations = 5  # Number of simulations per evaluation
repeats = 5  # Number of repetitions per experiment
initial_seeds = [0, 1, 2]  # Uniform initial seed nodes

# Define algorithm list and labels
algorithms = {
    'Greedy': 'greedy',
    'Degree': 'degree',
    'Random': 'random'
}

network_types = ['RG', 'BA', 'ER', 'WS']  # Four network topologies
assign_network_files = 'RG_network_100.csv'  # Network dataset for comparison
assign_model_type = 'IC'
assign_algo_name = 'greedy'  # Use greedy algorithm for dataset comparison
p1 = 0.3
budget_values = [5, 10, 15, 20]  # Uniform budget range
network_types = ['RG', 'BA', 'ER', 'WS']  # Four network topologies
model_types = ['IC', 'LT', 'SI', 'SIR', 'SEIR']  # Multiple propagation models

# Model-specific parameters
model_params = {
    'IC': {'p': 0.1},
    'LT': {'threshold': 0.5},
    'SI': {'beta': 0.5, 't_end': 20, 'steps': 1000},
    'SIR': {'beta': 0.5, 'gamma': 0.1, 't_end': 100, 'steps': 1000},
    'SEIR': {'beta': 0.5, 'gamma': 0.1, 'sigma': 0.2, 't_end': 150, 'steps': 1500}
}


# ---------------------------------------
# Dimension 1: Comparison of different suppression algorithms
# ---------------------------------------
print("\nDimension 1: Comparison of different suppression algorithms")

algorithm_results = {}
for algo_name in algorithms:
    algorithm_results[algo_name] = {}
    for budget in budget_values:
        algorithm_results[algo_name][budget] = []

# Calculate baseline propagation range
print(f"Calculating baseline propagation range (no suppression)...")
network_path = os.path.join(data_dir, assign_network_files)
pmi_baseline = PMinProblem(
    network_type='real',
    model_type=assign_model_type,
    initial_seeds=initial_seeds,
    budget=0,
    file_path=network_path,
    p=p1
)
baseline_affected = []
for _ in range(simulations * repeats):
    affected = pmi_baseline.simulate_propagation()
    baseline_affected.append(affected)
avg_baseline = np.mean(baseline_affected)
print(f"Baseline propagation range: {avg_baseline:.2f}")

for algo_name, algo_type in algorithms.items():
    print(f"\nRunning algorithm: {algo_name}")
    for budget in budget_values:
        print(f"Budget: {budget}")
        
        for rep in range(repeats):
            pmi_problem = PMinProblem(
                network_type='real',
                model_type=assign_model_type,
                initial_seeds=initial_seeds,
                budget=budget,
                algorithm=algo_type,
                file_path=network_path,
                p=p1
            )

            # Select blocking nodes
            if algo_type == assign_algo_name:
                blocked_nodes = pmi_problem.solve(num_simulations=2)
            else:
                blocked_nodes = pmi_problem.solve()

            # Evaluate blocking effect
            total_affected = 0
            for _ in range(simulations):
                affected = pmi_problem.simulate_propagation(blocked_nodes)
                total_affected += affected

            avg_affected = total_affected / simulations
            reduction = avg_baseline - avg_affected
            reduction_percentage = max(0, (reduction / avg_baseline) * 100) if avg_baseline > 0 else 0

            algorithm_results[algo_name][budget].append(reduction_percentage)

# Prepare visualization data
algorithm_plot_data = []
for algo_name in algorithms:
    for budget in budget_values:
        mean_reduction = np.mean(algorithm_results[algo_name][budget])
        std_reduction = np.std(algorithm_results[algo_name][budget])
        algorithm_plot_data.append({
            'Algorithm': algo_name,
            'Budget': budget,
            'Reduction_Rate': mean_reduction,
            'Std': std_reduction
        })

algorithm_df = pd.DataFrame(algorithm_plot_data)

print("\nDimension 1: Comparison results of different suppression algorithms")
print("Budget\tAlgorithm\t\tReduction Rate(%)")
for budget in budget_values:
    for algo_name in algorithms:
        mean_val = np.mean(algorithm_results[algo_name][budget])
        print(f"{budget}\t{algo_name.ljust(10)}	{mean_val:.2f} ± {np.std(algorithm_results[algo_name][budget]):.2f}")


# ---------------------------------------
# Visualization: Comparison results of the same suppression algorithm on the same dataset across different models
# ---------------------------------------

ax = sns.violinplot(
    data=algorithm_df,
    x="Budget",
    y="Reduction_Rate",
    hue="Algorithm",
    palette="muted",
    split=False,
    inner="box",
    linewidth=1
)
for i, algo in enumerate(algorithms):
    algo_data = algorithm_df[algorithm_df["Algorithm"] == algo]
    sns.stripplot(
        data=algo_data,
        x="Budget",
        y="Reduction_Rate",
        color=f'C{i}',
        size=6,
        alpha=0.4,
        jitter=True,
        ax=ax
    )
plt.title("Algorithm Comparison with Detailed Distributions", fontsize=18)
plt.xlabel("Block Budget k", fontsize=16)
plt.ylabel("Reduction Rate (%)", fontsize=16)
plt.legend(title="Algorithm", fontsize=14, loc="lower right", frameon=True, framealpha=0.8)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.tight_layout()
output_file = os.path.join(output_dir, 'pmin_algorithm_comparison.svg')
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.close()
print(f"Generated file: {output_file}")


# ---------------------------------------
# Dimension 2: Comparison of the same suppression algorithm across different datasets
# ---------------------------------------
print("\nDimension 2: Comparison of the same suppression algorithm across different datasets")

dataset_results = {}
for net_file in network_files:
    dataset_results[net_file] = {}
    for budget in budget_values:
        dataset_results[net_file][budget] = []

for net_file in network_files:
    net_type = net_file.split('_')[0]
    print(f"\nRunning network type: {net_type}")
    file_path = os.path.join(data_dir, net_file)

    graph = create_network('real', file_path=file_path)
    clustering = nx.average_clustering(graph)
    average_degree = 2 * graph.number_of_edges() / graph.number_of_nodes()
    print(f"Network properties - Clustering coefficient: {clustering:.4f}, Average degree: {average_degree:.2f}")

    # Calculate baseline propagation range for this network
    pmi_baseline_net = PMinProblem(
        network_type='real',
        model_type=assign_model_type,
        initial_seeds=initial_seeds,
        budget=0,
        file_path=file_path,
        p=p1
    )
    baseline_affected_net = []
    for _ in range(simulations * repeats):
        affected = pmi_baseline_net.simulate_propagation()
        baseline_affected_net.append(affected)
    avg_baseline_net = np.mean(baseline_affected_net)
    print(f"Baseline propagation range: {avg_baseline_net:.2f}")
    
    for budget in budget_values:
        print(f"Budget: {budget}")

        for rep in range(repeats):
            pmi_problem = PMinProblem(
                network_type='real',
                model_type=assign_model_type,
                initial_seeds=initial_seeds,
                budget=budget,
                algorithm=assign_algo_name,
                file_path=file_path,
                p=p1
            )

            # Select blocking nodes
            blocked_nodes = pmi_problem.solve(num_simulations=2)

            # Evaluate blocking effect
            total_affected = 0
            for _ in range(simulations):
                affected = pmi_problem.simulate_propagation(blocked_nodes)
                total_affected += affected

            avg_affected = total_affected / simulations
            reduction = avg_baseline_net - avg_affected
            reduction_percentage = max(0, (reduction / avg_baseline_net) * 100) if avg_baseline_net > 0 else 0

            dataset_results[net_file][budget].append(reduction_percentage)

# Prepare visualization data
dataset_plot_data = []
for net_file in network_files:
    net_type = net_file.split('_')[0]
    for budget in budget_values:
        mean_reduction = np.mean(dataset_results[net_file][budget])
        std_reduction = np.std(dataset_results[net_file][budget])
        dataset_plot_data.append({
            'Network': net_type,
            'Budget': budget,
            'Reduction_Rate': mean_reduction,
            'Std': std_reduction
        })

dataset_df = pd.DataFrame(dataset_plot_data)

# Print results table for Dimension 2
print("\nDimension 2: Comparison results of the same suppression algorithm across different datasets")
print("Budget\tNetwork Type\tReduction Rate(%)")
for budget in budget_values:
    for net_file in network_files:
        net_type = net_file.split('_')[0]
        mean_val = np.mean(dataset_results[net_file][budget])
        print(f"{budget}\t{net_type.ljust(10)}	{mean_val:.2f} ± {np.std(dataset_results[net_file][budget]):.2f}")


# ---------------------------------------
# Visualization: Comparison of the same algorithm across different datasets
# ---------------------------------------
# Prepare data for bar chart plotting
budget_groups = []
for net_file in network_files:
    net_type = net_file.split('_')[0]
    for budget in budget_values:
        mean_val = np.mean(dataset_results[net_file][budget])
        std_val = np.std(dataset_results[net_file][budget])
        budget_groups.append({
            'Network Type': net_type,
            'Budget': budget,
            'Reduction Rate': mean_val,
            'Std': std_val
        })
budget_groups_df = pd.DataFrame(budget_groups)

bar_width = 0.2
network_types = [net_file.split('_')[0] for net_file in network_files]
budgets = sorted(budget_groups_df["Budget"].unique())
for i, budget in enumerate(budgets):
    budget_data = budget_groups_df[budget_groups_df["Budget"] == budget]
    plt.bar(
        [x + i * bar_width for x in range(len(network_types))],
        budget_data["Reduction Rate"],
        width=bar_width,
        label=f"Budget = {budget}",
        alpha=0.8,
        yerr=budget_data["Std"],
        capsize=5
    )
plt.title("Dataset Comparison by Network Type and Budget", fontsize=18)
plt.xlabel("Network Type", fontsize=18)
plt.ylabel("Reduction Rate (%)", fontsize=18)
plt.xticks(
    [x + bar_width * (len(budgets) - 1) / 2 for x in range(len(network_types))],
    network_types,
    fontsize=16
)
min_reduction = budget_groups_df["Reduction Rate"].min()
max_reduction = budget_groups_df["Reduction Rate"].max()
y_min = max(0, min_reduction - 2)
y_max = max_reduction + 2
plt.yticks([y_min, round((y_min + y_max) / 2, 1), y_max], fontsize=16)
plt.legend(fontsize=16, loc="upper left", frameon=True, framealpha=0.8)
plt.grid(alpha=0.3, axis='y')
plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.2)
output_file = os.path.join(output_dir, 'pmin_dataset_comparison.svg')
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.close()
print(f"Generated file: {output_file}")


# ---------------------------------------
# Dimension 3: Comparison of the same suppression algorithm on the same dataset across different models
# ---------------------------------------
print("\nDimension 3: Comparison of the same suppression algorithm on the same dataset across different models")

model_results = {}
for model_type in model_types:
    model_results[model_type] = {}
    for budget in budget_values:
        model_results[model_type][budget] = []

for model_type in model_types:
    print(f"\nRunning model type: {model_type}")
    params = model_params[model_type]
    
    # Calculate baseline propagation range for this model
    pmi_baseline_model = PMinProblem(
        network_type='real',
        model_type=model_type,
        initial_seeds=initial_seeds,
        budget=0,
        file_path=network_path,
        **params
    )
    baseline_affected_model = []
    for _ in range(simulations * repeats):
        affected = pmi_baseline_model.simulate_propagation()
        baseline_affected_model.append(affected)
    avg_baseline_model = np.mean(baseline_affected_model)
    print(f"Baseline propagation range: {avg_baseline_model:.2f}")

    for budget in budget_values:
        print(f"Budget: {budget}")

        for rep in range(repeats):
            pmi_problem = PMinProblem(
                network_type='real',
                model_type=model_type,
                initial_seeds=initial_seeds,
                budget=budget,
                algorithm=assign_algo_name,
                file_path=network_path,
                **params
            )

            # Select blocking nodes
            blocked_nodes = pmi_problem.solve(num_simulations=2)

            # Evaluate blocking effect
            total_affected = 0
            for _ in range(simulations):
                affected = pmi_problem.simulate_propagation(blocked_nodes)
                total_affected += affected

            avg_affected = total_affected / simulations
            reduction = avg_baseline_model - avg_affected
            reduction_percentage = max(0, (reduction / avg_baseline_model) * 100) if avg_baseline_model > 0 else 0

            model_results[model_type][budget].append(reduction_percentage)

# Prepare visualization data
model_plot_data = []
for model_type in model_types:
    for budget in budget_values:
        mean_reduction = np.mean(model_results[model_type][budget])
        std_reduction = np.std(model_results[model_type][budget])
        model_plot_data.append({
            'Model': model_type,
            'Budget': budget,
            'Reduction_Rate': mean_reduction,
            'Std': std_reduction
        })

model_df = pd.DataFrame(model_plot_data)

# Print results table for Dimension 3
print("\nDimension 3: Comparison results of the same suppression algorithm on the same dataset across different models")
print("Budget\tModel Type\tReduction Rate(%)")
for budget in budget_values:
    for model_type in model_types:
        mean_val = np.mean(model_results[model_type][budget])
        print(f"{budget}\t{model_type.ljust(10)}	{mean_val:.2f} ± {np.std(model_results[model_type][budget]):.2f}")


# ---------------------------------------
# Visualization: Comparison of the same algorithm on the same dataset across different models
# ---------------------------------------
sns.lineplot(
    data=model_df,
    x="Budget",
    y="Reduction_Rate",
    hue="Model",
    style="Model",
    markers=True,
    errorbar=('ci', 95),
    linewidth=1.5,
    markersize=5
)
plt.title("Model Comparison", fontsize=18)
plt.xlabel("Block Budget k", fontsize=18)
plt.ylabel("Reduction Rate (%)", fontsize=18)
plt.legend(fontsize=16, loc="upper left", frameon=True, framealpha=0.8)
plt.xticks(budget_values, fontsize=16)
min_reduction = model_df["Reduction_Rate"].min()
max_reduction = model_df["Reduction_Rate"].max()
plt.yticks([min_reduction, round((min_reduction + max_reduction) / 2, 1), max_reduction], fontsize=16)
plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.2)
plt.grid(alpha=0.3)
output_file = os.path.join(output_dir, 'pmin_model_comparison.svg')
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.close()
print(f"Generated file: {output_file}")

print("\nPMin experiment evaluation plan completed!")
