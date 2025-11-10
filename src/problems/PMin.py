"""
Propagation Minimization Problem (PMi)
This problem aims to study how to minimize the spread of information or influence in a network.
"""

import os
import sys
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models.IC import IndependentCascadeModel
from src.models.LT import LinearThresholdModel
from src.models.SI import SIModel
from src.models.SIR import SIRModel
from src.models.SEIR import SEIRModel
from src.nets.nets import create_network

class PMinProblem:
    def __init__(self, network_type, model_type, initial_seeds, budget, algorithm='greedy', **kwargs):
        """
        Initialize the propagation minimization problem
        
        Parameters:
            network_type: Network type ('regular', 'small_world', 'scale_free', 'random', 'real')
            model_type: Propagation model type ('IC', 'LT', 'SI', 'SIR', 'SEIR')
            initial_seeds: Initial propagation sources (seed nodes)
            budget: Maximum number of nodes available for blocking
            algorithm: Algorithm to use ('greedy', 'degree', 'random')
            **kwargs: Other parameters
                - Network parameters: n, k, p_network, m, p, file_path
                - Model parameters: p (IC model propagation probability), thresholds (LT model thresholds), 
                           beta (infection rate), gamma (recovery rate), sigma (latency rate),
                           t_end (simulation duration), steps (simulation steps)
        """
        self.graph = create_network(network_type, **kwargs)
        self.model_type = model_type
        self.initial_seeds = initial_seeds
        self.budget = budget
        self.algorithm = algorithm
        self.kwargs = kwargs

        self.nodes = list(self.graph.nodes())
        self.total_nodes = len(self.nodes)

        for seed in initial_seeds:
            if seed not in self.nodes:
                raise ValueError(f"Seed node {seed} not found in the network")

    def _create_model(self, graph=None):
        """
        Create an appropriate propagation model instance based on model type and parameters
        
        Parameters:
            graph: Graph to use, if None, use the original graph
            
        Returns:
            Model instance
        """
        if graph is None:
            graph = self.graph

        if self.model_type == 'IC':
            p = self.kwargs.get('p', 0.5)
            return IndependentCascadeModel(graph, p=p)
        elif self.model_type == 'LT':
            thresholds = self.kwargs.get('thresholds', None)
            return LinearThresholdModel(graph, thresholds=thresholds)
        else:
            return None
            
    def simulate_propagation(self, blocked_nodes=None):
        """
        Simulate information propagation, considering blocked nodes
        
        Parameters:
            blocked_nodes: List of blocked nodes
        
        Returns:
            int: Number of nodes finally activated
        """
        temp_graph = self.graph.copy()

        if blocked_nodes:
            blocked_set = set(blocked_nodes)
            seeds_set = set(self.initial_seeds)
            blocked_set -= seeds_set
            temp_graph.remove_nodes_from(blocked_set)

        valid_seeds = [seed for seed in self.initial_seeds if seed in temp_graph]

        if not valid_seeds:
            return 0

        if self.model_type == 'IC' or self.model_type == 'LT':
            model = self._create_model(temp_graph)
            active_nodes = model.simulate(valid_seeds)
            return active_nodes
        elif self.model_type in ['SI', 'SIR', 'SEIR']:
            N = temp_graph.number_of_nodes()
            I0 = len(valid_seeds)
            beta = self.kwargs.get('beta', 0.5)
            if self.model_type == 'SI':
                model = SIModel(
                    beta=beta,
                    N=N,
                    I0=I0,
                    t_end=self.kwargs.get('t_end', 10),
                    t_steps=self.kwargs.get('steps', 1000)
                )
                results = model.simulate()
                return int(results['I'][-1])
            elif self.model_type == 'SIR':
                gamma = self.kwargs.get('gamma', 0.1)
                model = SIRModel(
                    beta=beta,
                    gamma=gamma,
                    N=N,
                    I0=I0,
                    R0=0,
                    t_end=self.kwargs.get('t_end', 100),
                    t_steps=self.kwargs.get('steps', 1000)
                )
                results = model.simulate()
                return int(results['I'][-1] + results['R'][-1])   
            elif self.model_type == 'SEIR':
                gamma = self.kwargs.get('gamma', 0.1)
                sigma = self.kwargs.get('sigma', 0.2)
                E0 = self.kwargs.get('E0', 0)
                model = SEIRModel(
                    beta=beta,
                    sigma=sigma,
                    gamma=gamma,
                    N=N,
                    E0=E0,
                    I0=I0,
                    R0=0,
                    t_end=self.kwargs.get('t_end', 150),
                    t_steps=self.kwargs.get('steps', 1500)
                )
                results = model.simulate()
                return int(results['E'][-1] + results['I'][-1] + results['R'][-1])
        else:
            raise ValueError(f"Unsupported propagation model: {self.model_type}")

    def solve_greedy(self, num_simulations=10):
        """
        Solve the propagation minimization problem using greedy algorithm
        
        Parameters:
            num_simulations: Number of simulations per evaluation to handle randomness
        
        Returns:
            list: List of optimal blocking nodes
        """
        blocked_nodes = []
        nodes_available = set(self.nodes) - set(self.initial_seeds)

        for _ in range(min(self.budget, len(nodes_available))):
            best_node = None
            best_reduction = -np.inf

            for node in nodes_available:
                current_blocked = blocked_nodes + [node]

                total_affected = 0
                for _ in range(num_simulations):
                    affected = self.simulate_propagation(current_blocked)
                    total_affected += affected

                avg_affected = total_affected / num_simulations

                if avg_affected < best_reduction or best_reduction == -np.inf:
                    best_reduction = avg_affected
                    best_node = node

            if best_node is not None:
                blocked_nodes.append(best_node)
                nodes_available.remove(best_node)
            else:
                break

        return blocked_nodes

    def solve_degree(self):
        """
        Solve the propagation minimization problem using degree centrality algorithm
        Select nodes with the highest degree for blocking
        
        Returns:
            list: List of blocking nodes
        """
        degrees = dict(self.graph.degree())
        available_nodes = [(node, degrees[node]) for node in self.nodes 
                         if node not in self.initial_seeds]
        available_nodes.sort(key=lambda x: x[1], reverse=True)
        blocked_nodes = [node for node, _ in available_nodes[:self.budget]]

        return blocked_nodes

    def solve_random(self):
        """
        Solve the propagation minimization problem using random algorithm
        Randomly select nodes for blocking
        
        Returns:
            list: List of blocking nodes
        """
        available_nodes = [node for node in self.nodes if node not in self.initial_seeds]
        np.random.seed(self.kwargs.get('seed', 42))
        blocked_nodes = list(np.random.choice(available_nodes, 
                                            size=min(self.budget, len(available_nodes)), 
                                            replace=False))

        return blocked_nodes

    def solve(self, num_simulations=10):
        """
        Solve the propagation minimization problem
        
        Parameters:
            num_simulations: Number of simulations per evaluation for greedy algorithm
        
        Returns:
            list: List of optimal blocking nodes
        """
        print(f"Using {self.algorithm} algorithm to select blocking nodes (budget={self.budget})...")
        
        if self.algorithm == 'greedy':
            return self.solve_greedy(num_simulations)
        elif self.algorithm == 'degree':
            return self.solve_degree()
        elif self.algorithm == 'random':
            return self.solve_random()
        else:
            raise ValueError(f"Unsupported algorithm: {self.algorithm}")

    def evaluate(self, blocked_nodes, num_simulations=100):
        """
        Evaluate the effectiveness of a given blocking strategy
        
        Parameters:
            blocked_nodes: List of blocked nodes
            num_simulations: Number of simulations
        
        Returns:
            tuple: (Average propagation range, Maximum propagation range, Minimum propagation range)
        """
        # Calculate baseline propagation range without blocking
        baseline_affected = []
        for _ in range(num_simulations):
            affected = self.simulate_propagation()
            baseline_affected.append(affected)

        avg_baseline = np.mean(baseline_affected)

        # Calculate propagation range with blocking
        with_block_affected = []
        for _ in range(num_simulations):
            affected = self.simulate_propagation(blocked_nodes)
            with_block_affected.append(affected)
        
        avg_affected = np.mean(with_block_affected)
        max_affected = np.max(with_block_affected)
        min_affected = np.min(with_block_affected)

        # Calculate blocking effect
        reduction = avg_baseline - avg_affected
        reduction_percentage = (reduction / avg_baseline) * 100 if avg_baseline > 0 else 0

        print(f"Blocking effect evaluation:")
        print(f"Baseline propagation range (no blocking): {avg_baseline:.2f}")
        print(f"Propagation range after blocking: avg={avg_affected:.2f}, max={max_affected:.2f}, min={min_affected:.2f}")
        print(f"Propagation range reduction: {reduction:.2f} ({reduction_percentage:.2f}%)")

        return avg_affected, max_affected, min_affected
