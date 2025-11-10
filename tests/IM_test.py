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
from src.problems.IM import IMProblem

data_dir = os.path.join(project_root, 'data', 'csv')
output_dir = os.path.join(os.path.dirname(__file__), 'output')


# ----------------------
# Parameter Setup
# ----------------------
budget_values = [5, 10, 15, 20]  # Different seed set sizes k
algorithms = ["greedy", "degree", "random"]  # Algorithms to use
propagation_models = ['IC', 'LT', 'SI', 'SIR', 'SEIR']  # Propagation models to use
model_params = {
    'IC': {'p': 0.1, 'max_steps': 15},  # IC model parameters
    'LT': {'thresholds': None},  # LT model parameters
    'SI': {'beta': 0.3},  # SI model parameters
    'SIR': {'beta': 0.3, 'gamma': 0.1},  # SIR model parameters
    'SEIR': {'beta': 0.3, 'sigma': 0.2, 'gamma': 0.1}  # SEIR model parameters
}
network_files = [# Network datasets
    'RG_network_100.csv',
    'BA_network_100.csv',
    'ER_network_100.csv',
    'WS_network_100.csv'
]
repeats = 10  # Number of repetitions per experiment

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
        print(f"Running algorithm: {algo}, k={k}...")
        
        im_problem = IMProblem(graph, k, assign_model_type, model_params[assign_model_type])
        
        spreads = []
        for _ in range(repeats):
            seed_nodes = im_problem.solve(algorithm=algo)
            spread = im_problem._evaluate_seeds(seed_nodes)
            spreads.append(spread)
        
        mean_spread = np.mean(spreads)
        std_spread = np.std(spreads)
        
        algo_comparison_data.append({
            "Algorithm": algo,
            "k": k,
            "Influence Spread": int(mean_spread),
            "Std. Dev": round(std_spread, 1)
        })

algo_comparison_df = pd.DataFrame(algo_comparison_data)
print("\nAlgorithm Comparison Data:")
print(algo_comparison_df.pivot(index="k", columns="Algorithm", values="Influence Spread"))


# ----------------------
# Visualization: Different Algorithms Comparison - Heatmap showing 3D parameter relations
# ----------------------
pivot_table = algo_comparison_df.pivot_table(index='Algorithm', columns='k', values='Influence Spread')
heatmap = sns.heatmap(
    pivot_table,
    annot=True,
    fmt=".1f",
    cmap="YlOrRd",
    linewidths=.5,
    cbar_kws={'label': 'Influence Spread'}
)
plt.title("Algorithm Comparison Heatmap", fontsize=18)
plt.xlabel("Seed Set Size", fontsize=16)
plt.ylabel("Algorithm", fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
cbar = heatmap.collections[0].colorbar
cbar.ax.tick_params(labelsize=14)
plt.tight_layout()
output_file = os.path.join(output_dir, "im_algorithm_comparison.svg")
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
            print(f"Running algorithm: {assign_algo_name}, dataset: {network_file}, k={k}...")
            
            im_problem = IMProblem(graph, k, assign_model_type, model_params[assign_model_type])
            
            spreads = []
            for _ in range(repeats):
                seed_nodes = im_problem.solve(algorithm=assign_algo_name)
                spread = im_problem._evaluate_seeds(seed_nodes)
                spreads.append(spread)
            
            mean_spread = np.mean(spreads)
            std_spread = np.std(spreads)
            
            network_type = network_file.split('_')[0]
            
            dataset_comparison_data.append({
                "Network Type": network_type,
                "k": k,
                "Influence Spread": int(mean_spread),
                "Std. Dev": round(std_spread, 1)
            })
    except Exception as e:
        print(f"Error processing network file {network_file}: {str(e)}")

dataset_comparison_df = pd.DataFrame(dataset_comparison_data)
print("\nDataset Comparison Data:")
print(dataset_comparison_df.pivot(index="k", columns="Network Type", values="Influence Spread"))


# ----------------------
# Visualization: Different Datasets Comparison (Stacked Bar Chart)
# ----------------------

dataset_pivot = dataset_comparison_df.pivot(
    index="Network Type", 
    columns="k", 
    values="Influence Spread"
)
dataset_pivot.plot(kind='bar', stacked=True, colormap='viridis', alpha=0.8)
plt.title("Dataset Comparison by Network Type and k", fontsize=18)
plt.xlabel("Network Type", fontsize=18)
plt.ylabel("Influence Spread", fontsize=18)
plt.legend(title="Budget (k)", fontsize=16, loc="upper left", frameon=True, framealpha=0.8)
if not dataset_comparison_df.empty:
    min_spread = dataset_comparison_df["Influence Spread"].min()
    max_spread = dataset_comparison_df.groupby("Network Type").sum()["Influence Spread"].max()
y_min = 0
y_max = max_spread + 5
plt.yticks([y_min, int(y_max / 2), y_max], fontsize=16)
plt.xticks(rotation=45, ha='right', fontsize=16)
plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.25)
plt.grid(alpha=0.3, axis='y')
output_file = os.path.join(output_dir, "im_dataset_comparison.svg")
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.show()


# ----------------------
# 3. Same Algorithm Same Dataset Different Models Comparison Experiment
# ----------------------
print("\n3. Same Algorithm Same Dataset Different Models Comparison Experiment...")
model_comparison_data = []

network_path = os.path.join(data_dir, assign_network_files)
print(f"Using data file: {network_path}")

for model in propagation_models:
    print(f"Using model: {model}")
    
    for k in budget_values:
        print(f"Running algorithm: {assign_algo_name}, model: {model}, k={k}...")
        im_problem = IMProblem(graph, k, model, model_params[model])
        
        spreads = []
        for _ in range(repeats):
            seed_nodes = im_problem.solve(algorithm=assign_algo_name)
            spread = im_problem._evaluate_seeds(seed_nodes)
            spreads.append(spread)
        
        mean_spread = np.mean(spreads)
        std_spread = np.std(spreads)
        
        model_comparison_data.append({
            "Propagation Model": model,
            "k": k,
            "Influence Spread": int(mean_spread),
            "Std. Dev": round(std_spread, 1)
        })

model_comparison_df = pd.DataFrame(model_comparison_data)
print("\nModel Comparison Data:")
print(model_comparison_df.pivot(index="k", columns="Propagation Model", values="Influence Spread"))


# ----------------------
# Visualization: Different Models Comparison
# ----------------------
sns.lineplot(
    data=model_comparison_df,
    x="k",
    y="Influence Spread",
    hue="Propagation Model",
    style="Propagation Model",
    markers=True,
    errorbar=('ci', 95),
    linewidth=1.5,
    markersize=5
)
plt.title("Model Comparison", fontsize=18)
plt.xlabel("Seed Set Size", fontsize=18)
plt.ylabel("Influence Spread", fontsize=18)
plt.legend(fontsize=16, loc="upper left", frameon=True, framealpha=0.8)
plt.xticks(budget_values, fontsize=16)
min_spread = model_comparison_df["Influence Spread"].min()
max_spread = model_comparison_df["Influence Spread"].max()
plt.yticks([min_spread, int((min_spread + max_spread) / 2), max_spread], fontsize=16)
plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.2)
plt.grid(alpha=0.3)
output_file = os.path.join(output_dir, "im_model_comparison.svg")
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.show()

print("\nIM experiment completed!")

