import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.nets.nets import create_network
from src.problems.IBM import IBMProblem

data_dir = os.path.join(project_root, 'data', 'csv')
output_dir = os.path.join(os.path.dirname(__file__), 'output')

# ----------------------
# Parameter Setup
# ----------------------
budget_values = [5, 10, 15, 20] # Different seed set sizes k
algorithms = ["greedy", "degree", "random"]  # Algorithms to use
propagation_models = ['IC', 'LT', 'SI', 'SIR', 'SEIR'] # Propagation models to use
model_params = { #model parameters
    'IC': {'p': 0.3, 'max_steps': 15},
    'LT': {'thresholds': None},
    'SI': {'beta': 0.5, 't_end': 20},
    'SIR': {'beta': 0.5, 'gamma': 0.1, 't_end': 20},
    'SEIR': {'beta': 0.5, 'gamma': 0.1, 'alpha': 0.2, 't_end': 20} 
}
network_files = [# Network datasets
    'RG_network_100.csv',
    'BA_network_100.csv',
    'ER_network_100.csv',
    'WS_network_100.csv'
]
repeats = 5 # Number of repetitions per experiment
seed_nodes = [0, 1, 2]  # Initial seed nodes

assign_network_files = 'RG_network_100.csv'  # Network dataset for comparison
assign_model_type = 'IC' # Propagation model for comparison
assign_algo_name = 'greedy'  # Same algorithm for comparison


# ----------------------
# 1. Different Algorithms Comparison Experiment
# ----------------------
print("\n1. Different Algorithms Comparison Experiment...")
algo_comparison_data = []

network_path = os.path.join(data_dir, assign_network_files)
print(f"Using data file: {network_path}")
graph = create_network('real', file_path=network_path)
print(f"Network nodes: {graph.number_of_nodes()}, edges: {graph.number_of_edges()}")

for algo in algorithms:
    for k in budget_values:
        print(f"Running algorithm: {algo}, budget={k}...")
        
        ibm_problem = IBMProblem(
            graph=graph,
            budget=k,
            competitor_seeds=seed_nodes,
            model_type=assign_model_type,
            network_type=None,
            network_params=model_params[assign_model_type],
            repeats=repeats,
            algorithm=algo
        )
        
        reductions = []
        for _ in range(repeats):
            blocked_nodes = ibm_problem.solve()
            evaluation = ibm_problem.evaluate_blocking_effectiveness(blocked_nodes)
            relative_reduction = evaluation['relative_reduction']
            print(f"evaluation1: {evaluation}")
            reductions.append(relative_reduction)
        
        mean_reduction = np.mean(reductions)
        std_reduction = np.std(reductions)
        
        algo_comparison_data.append({
            "Algorithm": algo,
            "Budget": k,
            "Reduction Rate": round(mean_reduction, 1),
            "Std. Dev": round(std_reduction, 1)
        })

algo_comparison_df = pd.DataFrame(algo_comparison_data)
print("\nAlgorithm Comparison Data:")
print(algo_comparison_df.pivot(index="Budget", columns="Algorithm", values="Reduction Rate"))

# ----------------------
# Visualization: Different Algorithm Comparison
# ----------------------
ax = sns.boxplot(
    data=algo_comparison_df,
    x="Budget",
    y="Reduction Rate",
    hue="Algorithm",
    palette="Set3"
)
for i, algo in enumerate(algorithms):
    algo_data = algo_comparison_df[algo_comparison_df["Algorithm"] == algo]
    sns.stripplot(
        data=algo_data,
        x="Budget",
        y="Reduction Rate",
        color=f'C{i}',
        size=8,
        alpha=0.6,
        jitter=True,
        ax=ax
    )
plt.title("Algorithm Comparison with Distribution Features", fontsize=18)
plt.xlabel("Block Budget k", fontsize=16)
plt.ylabel("Reduction Rate (%)", fontsize=16)
plt.legend(title="Algorithm", fontsize=14, loc="upper left", frameon=True, framealpha=0.8)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.tight_layout()
output_file = os.path.join(output_dir, "ibm_algorithm_comparison.svg")
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.show()


# ----------------------
# 2. Same Algorithm Different Datasets Comparison Experiment
# ----------------------
print("\n2. Same Algorithm Different Datasets Comparison Experiment...")
dataset_comparison_data = []

for network_file in network_files:
    network_path = os.path.join(data_dir, network_file)
    print(f"Using data file: {network_path}")
    
    try:
        graph = create_network('real', file_path=network_path)
        print(f"Network: {network_file}, nodes: {graph.number_of_nodes()}, edges: {graph.number_of_edges()}")
        
        for k in budget_values:
            print(f"Running algorithm: {assign_algo_name}, dataset: {network_file}, budget={k}...")
            
            ibm_problem = IBMProblem(
                graph=graph,
                budget=k,
                competitor_seeds=seed_nodes,
                model_type=assign_model_type,
                network_type=None,
                network_params=model_params[assign_model_type],
                repeats=repeats,
                algorithm=assign_algo_name
            )
            
            reductions = []
            for _ in range(repeats):
                blocked_nodes = ibm_problem.solve()
                evaluation = ibm_problem.evaluate_blocking_effectiveness(blocked_nodes)
                relative_reduction = evaluation['relative_reduction']
                print(f"evaluation2: {evaluation}")
                reductions.append(relative_reduction)
            
            mean_reduction = np.mean(reductions)
            std_reduction = np.std(reductions)
            network_type = network_file.split('_')[0]
            
            dataset_comparison_data.append({
                "Network Type": network_type,
                "Budget": k,
                "Reduction Rate": round(mean_reduction, 1),
                "Std. Dev": round(std_reduction, 1)
            })
    except Exception as e:
        print(f"Error processing network file {network_file}: {str(e)}")

dataset_comparison_df = pd.DataFrame(dataset_comparison_data)
print("\nDataset Comparison Data:")
print(dataset_comparison_df.pivot(index="Budget", columns="Network Type", values="Reduction Rate"))

# ----------------------
# Visualization: Different Dataset Comparison
# ----------------------
bar_width = 0.2
network_types = dataset_comparison_df["Network Type"].unique()
budgets = sorted(dataset_comparison_df["Budget"].unique())
for i, budget in enumerate(budgets):
    budget_data = dataset_comparison_df[dataset_comparison_df["Budget"] == budget]
    plt.bar(
        [x + i * bar_width for x in range(len(network_types))],
        budget_data["Reduction Rate"],
        width=bar_width,
        label=f"Budget = {budget}",
        alpha=0.8
    )
plt.title("Dataset Comparison by Network Type and Budget", fontsize=18)
plt.xlabel("Network Type", fontsize=18)
plt.ylabel("Reduction Rate (%)", fontsize=18)
plt.xticks(
    [x + bar_width * (len(budgets) - 1) / 2 for x in range(len(network_types))],
    network_types,
    fontsize=16
)
min_reduction = dataset_comparison_df["Reduction Rate"].min()
max_reduction = dataset_comparison_df["Reduction Rate"].max()
y_min = max(0, min_reduction - 2)
y_max = max_reduction + 2
plt.yticks([y_min, round((y_min + y_max) / 2, 1), y_max], fontsize=16)
plt.legend(fontsize=16, loc="upper left", frameon=True, framealpha=0.8)
plt.grid(alpha=0.3, axis='y')
plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.2)
output_file = os.path.join(output_dir, "ibm_dataset_comparison.svg")
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.show()


# ----------------------
# 3. Same Algorithm Same Dataset Different Models Comparison Experiment
# ----------------------
print("\n3. Same Algorithm Same Dataset Different Models Comparison Experiment...")
model_comparison_data = []

network_path = os.path.join(data_dir, assign_network_files)
print(f"Using data file: {network_path}")
graph = create_network('real', file_path=network_path)

for model in propagation_models:
    print(f"Using model: {model}")
    
    for k in budget_values:
        print(f"Running algorithm: {assign_algo_name}, model: {model}, budget={k}...")
        
        ibm_problem = IBMProblem(
            graph=graph,
            budget=k,
            competitor_seeds=seed_nodes,
            model_type=model,
            network_type=None,
            network_params=model_params[model],
            repeats=repeats,
            algorithm=assign_algo_name
        )
        
        reductions = []
        for _ in range(repeats):
            blocked_nodes = ibm_problem.solve()
            evaluation = ibm_problem.evaluate_blocking_effectiveness(blocked_nodes)
            relative_reduction = evaluation['relative_reduction']
            print(f"evaluation3: {evaluation}")
            reductions.append(relative_reduction)
        
        mean_reduction = np.mean(reductions)
        std_reduction = np.std(reductions)
        
        model_comparison_data.append({
            "Propagation Model": model,
            "Budget": k,
            "Reduction Rate": round(mean_reduction, 1),
            "Std. Dev": round(std_reduction, 1)
        })

model_comparison_df = pd.DataFrame(model_comparison_data)
print("\nModel Comparison Data:")
print(model_comparison_df.pivot(index="Budget", columns="Propagation Model", values="Reduction Rate"))

# ----------------------
# Visualization: Different Model Comparison
# ----------------------
sns.lineplot(
    data=model_comparison_df,
    x="Budget",
    y="Reduction Rate",
    hue="Propagation Model",
    style="Propagation Model",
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
min_reduction = model_comparison_df["Reduction Rate"].min()
max_reduction = model_comparison_df["Reduction Rate"].max()
plt.yticks([min_reduction, round((min_reduction + max_reduction) / 2, 1), max_reduction], fontsize=16)
plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.2)
plt.grid(alpha=0.3)
output_file = os.path.join(output_dir, "ibm_model_comparison.svg")
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.show()


print("\nIBM experiment completed!")
