import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)
from src.problems.PMax import PMaxProblem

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
    'SI': {'beta': 0.3, 'max_steps': 50, 'num_simulations': 10},  # SI model parameters
    'SIR': {'beta': 0.3, 'gamma': 0.1, 'max_steps': 50, 'num_simulations': 10},  # SIR model parameters
    'SEIR': {'beta': 0.3, 'gamma': 0.1, 'sigma': 0.2, 'max_steps': 50, 'num_simulations': 10}  # SEIR model parameters
}
network_files = [# Network datasets
    'RG_network_100.csv',
    'BA_network_100.csv',
    'ER_network_100.csv',
    'WS_network_100.csv'
]
repeats = 10 # Number of repetitions per experiment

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

for algo in algorithms:
    for k in budget_values:
        print(f"Running algorithm: {algo}, k={k}...")

        spreads = []
        for _ in range(repeats):
            try:
                pma_problem = PMaxProblem(
                    network_type='real', 
                    model_type=assign_model_type,
                    algorithm=algo,
                    file_path=network_path,
                    p=0.1
                )

                spread, seeds = pma_problem.solve(max_iter=k)
                spreads.append(spread)

            except Exception as e:
                print(f"Error: {e}")

        if spreads:
            mean_spread = np.mean(spreads)
            std_spread = np.std(spreads)
            
            algo_comparison_data.append({
                "Algorithm": algo,
                "k": k,
                "Propagation Range": int(mean_spread),
                "Std. Dev": round(std_spread, 1)
            })

algo_comparison_df = pd.DataFrame(algo_comparison_data)
print("\nAlgorithm Comparison Data:")
print(algo_comparison_df.pivot(index="k", columns="Algorithm", values="Propagation Range"))

# ----------------------
# Visualization: Different Algorithms Comparison - Radar chart showing multi-dimensional performance
# ----------------------
if not algo_comparison_df.empty:
    pivot_table = algo_comparison_df.pivot(index='Algorithm', columns='k', values='Propagation Range')
    categories = [f'k={k}' for k in budget_values]  # 角度标签
    algorithms = pivot_table.index.tolist()  # 不同算法

    angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
    categories = categories + [categories[0]]
    angles = angles + [angles[0]]

    for i, algo in enumerate(algorithms):
        values = pivot_table.loc[algo].tolist()
        values = values + [values[0]]
        plt.polar(angles, values, 'o-', linewidth=2, label=algo)
        plt.fill(angles, values, alpha=0.1)
    
    plt.xticks(angles[:-1], categories[:-1], fontsize=14)
    plt.yticks(fontsize=12)
    plt.title('Algorithm Performance Radar Chart', fontsize=18)
    plt.legend(fontsize=14, loc='upper right', bbox_to_anchor=(1.2, 1.1))
    plt.tight_layout()
    output_file = os.path.join(output_dir, "pma_algorithm_comparison.svg")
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
        pma_problem = PMaxProblem(
            network_type='real', 
            model_type=assign_model_type,
            algorithm=assign_algo_name,
            file_path=network_path,
            p=0.1
        )
        print(f"Network: {network_file}, nodes: {pma_problem.graph.number_of_nodes()}, edges: {pma_problem.graph.number_of_edges()}")
        
        for k in budget_values:
            print(f"Running algorithm: {assign_algo_name}, dataset: {network_file}, k={k}...")
            
            spreads = []
            for _ in range(repeats):
                try:
                    pma_problem = PMaxProblem(
                        network_type='real', 
                        model_type=assign_model_type,
                        algorithm=assign_algo_name,
                        file_path=network_path,
                        p=0.1
                    )
                      
                    spread, seeds = pma_problem.solve(max_iter=k)
                    spreads.append(spread)
                    
                except Exception as e:
                    print(f"Error: {e}")

            if spreads:
                mean_spread = np.mean(spreads)
                std_spread = np.std(spreads)
                
                network_type = network_file.split('_')[0]
                
                dataset_comparison_data.append({
                    "Network Type": network_type,
                    "k": k,
                    "Propagation Range": int(mean_spread),
                    "Std. Dev": round(std_spread, 1)
                })
    except Exception as e:
        print(f"Error processing network file {network_file}: {str(e)}")

dataset_comparison_df = pd.DataFrame(dataset_comparison_data)
print("\nDataset Comparison Data:")
print(dataset_comparison_df.pivot(index="k", columns="Network Type", values="Propagation Range"))

# ----------------------
# Visualization: Different Datasets Comparison (Heatmap)
# ----------------------
dataset_pivot = dataset_comparison_df.pivot(
    index="Network Type", 
    columns="k", 
    values="Propagation Range"
)

heatmap = sns.heatmap(
    dataset_pivot, 
    annot=True, 
    fmt=".1f",
    cmap="YlOrRd",
    linewidths=0.5, 
    linecolor="white",
    cbar_kws={"label": "Propagation Range"}
)

plt.title("Dataset Comparison Heatmap", fontsize=18)
plt.xlabel("Budget (k)", fontsize=18)
plt.ylabel("Network Type", fontsize=18)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
cbar = heatmap.collections[0].colorbar
cbar.ax.tick_params(labelsize=16)
plt.subplots_adjust(left=0.2, right=0.95, top=0.9, bottom=0.2)
output_file = os.path.join(output_dir, "pma_dataset_comparison.svg")
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.show()

# ----------------------
# 3. Same Algorithm (Greedy) Same Dataset Different Models Comparison Experiment
# ----------------------
print("\n3. Same Algorithm (Greedy) Same Dataset Different Models Comparison Experiment...")
model_comparison_data = []


network_path = os.path.join(data_dir, assign_network_files)
print(f"Using data file: {network_path}")

for model in propagation_models:
    sample_problem = PMaxProblem(
        network_type='real', 
        model_type=model,
        algorithm=assign_algo_name,
        file_path=network_path,
        **model_params[model]
    )
    print(f"Using model: {model}, network nodes: {sample_problem.graph.number_of_nodes()}")
    
    for k in budget_values:
        print(f"Running algorithm: greedy, model: {model}, k={k}...")

        spreads = []
        for _ in range(repeats):
            try:
                pma_problem = PMaxProblem(
                    network_type='real', 
                    model_type=model,
                    algorithm=assign_algo_name,
                    file_path=network_path,
                    **model_params[model]
                )

                spread, seeds = pma_problem.solve(max_iter=k)
                spreads.append(spread)

            except Exception as e:
                print(f"Error: {e}")

        if spreads:
            mean_spread = np.mean(spreads)
            std_spread = np.std(spreads)

            model_comparison_data.append({
                "Propagation Model": model,
                "k": k,
                "Propagation Range": int(mean_spread),
                "Std. Dev": round(std_spread, 1)
            })

model_comparison_df = pd.DataFrame(model_comparison_data)
print("\nModel Comparison Data:")
print(model_comparison_df.pivot(index="k", columns="Propagation Model", values="Propagation Range"))

# ----------------------
# Visualization: Different Models Comparison
# ----------------------
sns.lineplot(
    data=model_comparison_df,
    x="k",
    y="Propagation Range",
    hue="Propagation Model",
    style="Propagation Model",
    markers=True,
    errorbar=('ci', 95),
    linewidth=1.5,
    markersize=5
)
plt.title("Model Comparison", fontsize=18)
plt.xlabel("Seed Set Size", fontsize=18)
plt.ylabel("Propagation Range", fontsize=18)
plt.legend(fontsize=16, loc="upper left", frameon=True, framealpha=0.8)
plt.xticks(budget_values, fontsize=16)
if not model_comparison_df.empty:
    min_spread = model_comparison_df["Propagation Range"].min()
    max_spread = model_comparison_df["Propagation Range"].max()
    plt.yticks([min_spread, int((min_spread + max_spread) / 2), max_spread], fontsize=16)
plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.2)

plt.grid(alpha=0.3)
output_file = os.path.join(output_dir, "pma_model_comparison.svg")
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.show()

print("\nPMa experiment completed!")
