"""
Influence Maximization Problem (IM)
This problem aims to find the optimal set of initial nodes to maximize influence spread in a network
"""

import random
import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models.IC import IndependentCascadeModel
from src.models.LT import LinearThresholdModel
from src.models.SI import SIModel
from src.models.SIR import SIRModel
from src.models.SEIR import SEIRModel

class IMProblem:
    def __init__(self, graph, budget, propagation_model='IC', model_params=None):
        """
        Initialize IM problem
        
        Args:
            graph: Input graph structure
            budget: Maximum number of nodes to select
            propagation_model: Propagation model to use ('IC', 'LT', 'SI', 'SIR', 'SEIR')
            model_params: Additional parameters for the propagation model
        """
        self.graph = graph
        self.budget = budget
        self.propagation_model = propagation_model
        self.model_params = model_params if model_params is not None else {}
        self.node_count = graph.number_of_nodes()
    
    def _create_model(self, seeds=None):
        """
        Create an appropriate propagation model instance based on model type and parameters
        
        Args:
            seeds: Initial seed node set (optional)
            
        Returns:
            Model instance
        """
        if self.propagation_model == 'IC':
            p = self.model_params.get('p', 0.1)
            max_steps = self.model_params.get('max_steps', 15)
            return IndependentCascadeModel(self.graph, p, max_steps=max_steps)
        
        elif self.propagation_model == 'LT':
            thresholds = self.model_params.get('thresholds', None)
            max_steps = self.model_params.get('max_steps', 10)
            return LinearThresholdModel(self.graph, thresholds=thresholds, max_steps=max_steps)
        
        elif self.propagation_model == 'SI':
            beta = self.model_params.get('beta', 0.3)
            N = self.node_count
            I0 = len(seeds) if seeds is not None else self.model_params.get('I0', 5)
            t_end = self.model_params.get('t_end', 30)
            return SIModel(beta, N, I0, t_end)
        
        elif self.propagation_model == 'SIR':
            beta = self.model_params.get('beta', 0.35)
            gamma = self.model_params.get('gamma', 0.1)
            N = self.node_count
            I0 = len(seeds) if seeds is not None else self.model_params.get('I0', 5)
            R0 = self.model_params.get('R0', 0)
            t_end = self.model_params.get('t_end', 60)
            return SIRModel(beta, gamma, N, I0, R0, t_end)
        
        elif self.propagation_model == 'SEIR':
            beta = self.model_params.get('beta', 0.7)
            sigma = self.model_params.get('sigma', 1/5)
            gamma = self.model_params.get('gamma', 1/10)
            N = self.node_count
            if seeds is not None:
                E0 = len(seeds) // 2
                I0 = len(seeds) - E0
            else:
                E0 = self.model_params.get('E0', 20)
                I0 = self.model_params.get('I0', 5)
            R0 = self.model_params.get('R0', 0)
            t_end = self.model_params.get('t_end', 120)
            return SEIRModel(beta, sigma, gamma, N, E0, I0, R0, t_end)
        
        else:
            raise ValueError(f"Unsupported propagation model: {self.propagation_model}")

    def _evaluate_seeds(self, seeds):
        """
        Evaluate the influence of given seeds using the specified propagation model
        
        Args:
            seeds: Initial seed set
            
        Returns:
            int: Number of affected nodes
        """
        model = self._create_model(seeds)
        
        if self.propagation_model in ['IC', 'LT']:
            total_activated = model.simulate(seeds)
            return total_activated
        
        elif self.propagation_model in ['SI', 'SIR', 'SEIR']:
            model.simulate()
            if self.propagation_model == 'SI':
                return int(model.results['I'][-1])
            elif self.propagation_model == 'SIR':
                return int(model.results['I'][-1] + model.results['R'][-1])
            elif self.propagation_model == 'SEIR':
                return int(model.results['E'][-1] + model.results['I'][-1] + model.results['R'][-1])
        
        else:
            raise ValueError(f"Unsupported propagation model: {self.propagation_model}")

    def solve(self, algorithm='greedy'):
        """
        Solve the influence maximization problem
        
        Args:
            algorithm: Algorithm to use ('greedy', 'degree', 'random')
            
        Returns:
            list: Optimal initial node set
        """
        if algorithm == 'greedy':
            return self._greedy_algorithm()
        elif algorithm == 'degree':
            return self._degree_algorithm()
        elif algorithm == 'random':
            return self._random_algorithm()
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

    def _greedy_algorithm(self):
        """
        Greedy algorithm for influence maximization
        Select nodes that maximize marginal gain in influence
        
        Returns:
            list: Optimal initial node set
        """
        seeds = []
        for _ in range(self.budget):
            best_node = -1
            best_influence = 0
            for node in self.graph.nodes():
                if node not in seeds:
                    current_seeds = seeds + [node]
                    influence = self._evaluate_seeds(current_seeds)
                    if influence > best_influence:
                        best_influence = influence
                        best_node = node
            if best_node != -1:
                seeds.append(best_node)
        return seeds
    
    def _degree_algorithm(self):
        """
        Degree-based heuristic algorithm for influence maximization
        Select nodes with highest degrees
        
        Returns:
            list: Initial node set with highest degrees
        """
        degrees = {node: self.graph.degree(node) for node in self.graph.nodes()}
        sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
        return [node for node, _ in sorted_nodes[:self.budget]]
    
    def _random_algorithm(self):
        """
        Random algorithm for influence maximization
        Select nodes randomly
        
        Returns:
            list: Randomly selected initial node set
        """
        nodes = list(self.graph.nodes())
        return random.sample(nodes, min(self.budget, len(nodes)))

