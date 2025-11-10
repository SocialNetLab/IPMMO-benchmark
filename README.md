# IPMMO: Unifying Benchmarks and Models for Propagation Optimization

## Project Overview
The problem of propagation optimization has always been a complex optimization issue. Its difficulty stems from the diversity of
problems, propagation models, and scenarios, as well as the lack of unified standards. This paper integrates existing models and network scenarios to construct unified benchmarks named IPMMO. It consists 6 typical optimization problems, named Influence Maximization, Influence Blocking Maximization, Propagation Maximization, and Propagation Minimization, Opinion Consensus, Opinion Diversity. The problems are mapped
onto three types of models, ultimately giving rise to multiple optimization tasks, with the most commonly used measurement for evaluation.
7 kinds of network are introduced as network testing environments, including regular, random, scale-free, small-world, and several real-world
networks. This research addresses the issues of the absence of benchmarks and unified test standards, thus promoting the standardization of
optimization objectives in this field.

## Project Structure
```
IPMMO-benchmark/
├── README.md                # Project documentation
├── requirements.txt         # Dependencies list
├── data/                    # Data directory
│   └── csv/                 # Network data in CSV format
├── src/                     # Source code directory
│   ├── models/              # Propagation model implementations
│   ├── nets/                # Network generation and processing tools
│   └── problems/            # Problem definitions and solving methods
└── tests/                   # Test and experiment scripts
    └── output/              # Experiment results output directory
```

## Installation Guide
- Python 3.13.9
- Install dependencies: `pip install -r requirements.txt`

## Supported Network Topologies

| Network Type | Number of Nodes | Parameters | Description |
|-------------|----------------|------------|-------------|
| Regular Graph (RG) | 100 | k=2 | Regular network where each node connects to k nearest neighbors |
| Watts-Strogatz (WS) | 100 | p=0.2, 0.5, 0.8 | Small-world network with p as rewiring probability |
| Barabási-Albert (BA) | 100 | k=2 | Scale-free network with preferential attachment mechanism |
| Erdős-Rényi (ER) | 100 | p=0.2 | Random graph with edge connection probability p |
| Real-World Networks | 100+ | - | Includes real social networks such as Facebook, email-Eu-core, primaryschool, etc. |

## Problem Definitions

### 1. Influence Maximization (IM)
Select k seed nodes to maximize the number of nodes ultimately influenced during the information propagation process.

### 2. Influence Blocking Maximization (IBM)
In a competitive environment, select k blocking nodes to maximize the blocking effect on the target influence propagation.

### 3. Propagation Maximization (PMax)
Maximize the overall propagation effect by optimizing network characteristics or propagation parameters.

### 4. Propagation Minimization (PMin)
Minimize the spread of harmful information or diseases through optimization strategies.

### 5. Opinion Consensus (OC)
Promote the convergence of opinions in the network through appropriate strategies.

### 6. Opinion Diversity (OD)
Maintain or enhance the diversity of opinions in the network.

## Propagation Models

### 1. Information Propagation Models
- **IC Model**: Independent Cascade Model. Once activated, a node independently attempts to activate its neighbors with a certain probability.
- **LT Model**: Linear Threshold Model. A node is activated when the cumulative influence it receives exceeds a threshold.

### 2. Epidemic Models
- **SI Model**: Susceptible-Infected Model. Nodes remain infected once infected.
- **SIR Model**: Susceptible-Infected-Recovered Model. Infected nodes can recover and gain immunity.
- **SEIR Model**: Susceptible-Exposed-Infected-Recovered Model. Adds a latent period stage.

### 3. Opinion Dynamics Models
- **DeGroot Model**: Opinion update model based on social influence.
- **DW Model**: Deffuant-Weisbuch Model considering bounded confidence in opinion dynamics.

## How to Run Tests

```bash
# Run Influence Maximization test
python tests/IM_test.py

# Run Influence Blocking Maximization test
python tests/IBM_test.py

# Run Propagation Maximization test
python tests/PMax_test.py

# Run Propagation Minimization test
python tests/PMin_test.py

# Run Opinion Consensus test
python tests/OC_test.py

# Run Opinion Diversity test
python tests/OD_test.py
```

Test results will be saved in the `tests/output/` directory.

## Evaluation Metrics

### Information Propagation Problems
- Propagation Scope: Number of nodes ultimately activated
- Propagation Speed: Number of steps required to reach a stable state
- Algorithm Efficiency: Computational time and resource consumption

### Opinion Evolution Problems
- Diversity Metrics: Standard Deviation, Coefficient of Variation, Entropy, Polarization Index, Dispersion
- Convergence Metrics: Time required to reach consensus
- Stability Metrics: Degree of opinion change before and after strategy adjustment

## Experiment Results
After running tests, the framework generates various visualization charts in SVG format, including algorithm comparisons, network topology performance comparisons, and propagation model effect comparisons. All results are saved in the `tests/output/` directory.