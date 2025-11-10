"""
Propagation Maximization Problem (PMax)
This problem aims to study how to maximize the spread of information or influence in a network
"""
import os
import sys
import random

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models.IC import IndependentCascadeModel as IC
from src.models.LT import LinearThresholdModel as LT
from src.models.SI import SIModel as SI
from src.models.SIR import SIRModel as SIR
from src.models.SEIR import SEIRModel as SEIR
from src.nets.nets import create_network

class PMaxProblem:
    def __init__(self, network_type='real', file_path=None, model_type='IC',
                 thresholds=None, algorithm='greedy', graph=None, **kwargs):
        """
        Initialize PMaxProblem instance
        
        Args:
        - network_type: Network type, supports 'real', 'custom'
        - file_path: Real network file path (when network_type='real')
        - model_type: Propagation model type, supports 'IC', 'LT', 'SI', 'SIR', 'SEIR'
        - thresholds: LT model thresholds list
        - algorithm: Algorithm choice, supports 'greedy', 'degree', 'random'
        - graph: Custom network object (when network_type='custom')
        - **kwargs: Additional model parameters
        """
        if algorithm not in ['greedy', 'degree', 'random']:
            raise ValueError(f"Unsupported algorithm: {algorithm}. Supported algorithms: 'greedy', 'degree', 'random'")

        if model_type not in ['IC', 'LT', 'SI', 'SIR', 'SEIR']:
            raise ValueError(f"Unsupported model type: {model_type}. Supported models: 'IC', 'LT', 'SI', 'SIR', 'SEIR'")

        self.algorithm = algorithm
        self.model_type = model_type

        if network_type == 'custom' and graph is not None:
            self.graph = graph
        elif network_type == 'real' and file_path:
            self.graph = create_network(network_type, file_path=file_path)
        else:
            raise ValueError("Invalid network configuration: For 'real' network, file_path is required. For 'custom' network, graph is required.")

        self._initialize_model(thresholds, **kwargs)

    def _initialize_model(self, thresholds, **kwargs):
        """
        Initialize propagation model based on the specified model type
        """
        N = self.graph.number_of_nodes()

        if self.model_type == 'IC':
            ic_p = kwargs.get('p', 0.1)
            max_steps = kwargs.get('max_steps', 10)
            random_state = kwargs.get('random_state', None)
            self.model = IC(self.graph, p=ic_p, max_steps=max_steps, random_state=random_state)
        elif self.model_type == 'LT':
            lt_thresholds = thresholds if thresholds is not None else kwargs.get('thresholds', None)
            self.model = LT(self.graph, thresholds=lt_thresholds)
        elif self.model_type == 'SI':
            beta = kwargs.get('beta', 0.3)
            I0 = kwargs.get('I0', 1)
            t_end = kwargs.get('max_steps', 10)
            t_steps = kwargs.get('t_steps', 100)
            self.model = SI(beta=beta, N=N, I0=I0, t_end=t_end, t_steps=t_steps)
        elif self.model_type == 'SIR':
            beta = kwargs.get('beta', 0.3)
            gamma = kwargs.get('gamma', 0.1)
            I0 = kwargs.get('I0', 1)
            R0 = kwargs.get('R0', 0)
            t_end = kwargs.get('max_steps', 10)
            t_steps = kwargs.get('t_steps', 100)
            self.model = SIR(beta=beta, gamma=gamma, N=N, I0=I0, R0=R0, t_end=t_end, t_steps=t_steps)
        elif self.model_type == 'SEIR':
            beta = kwargs.get('beta', 0.3)
            sigma = kwargs.get('sigma', 0.2)
            gamma = kwargs.get('gamma', 0.1)
            E0 = kwargs.get('E0', 0)
            I0 = kwargs.get('I0', 1)
            R0 = kwargs.get('R0', 0)
            t_end = kwargs.get('max_steps', 10)
            t_steps = kwargs.get('t_steps', 100)
            self.model = SEIR(beta=beta, sigma=sigma, gamma=gamma, N=N, E0=E0, I0=I0, R0=R0, t_end=t_end, t_steps=t_steps)

    def solve(self, max_iter=5):
        """
        Solve the maximum influence problem based on the selected algorithm
        
        Args:
        - max_iter: Maximum number of iterations (used by greedy algorithm) or number of seed nodes to select
        
        Returns:
        - spread: Maximum propagation range
        - seeds: List of selected seed nodes
        """
        if self.algorithm == 'greedy':
            return self._solve_greedy(max_iter)
        elif self.algorithm == 'degree':
            return self._solve_degree(max_iter)
        elif self.algorithm == 'random':
            return self._solve_random(max_iter)

    def _solve_greedy(self, k):
        """
        Select k seed nodes using greedy algorithm
        """
        seeds = []
        candidates = list(self.graph.nodes())

        for _ in range(k):
            best_spread = 0
            best_node = None
            for node in candidates:
                current_seeds = seeds + [node]
                current_spread = self.evaluate(current_seeds)
                if current_spread > best_spread:
                    best_spread = current_spread
                    best_node = node
            if best_node is not None:
                seeds.append(best_node)
                candidates.remove(best_node)

        total_spread = self.evaluate(seeds)
        return total_spread, seeds

    def _solve_degree(self, k):
        """
        Select k seed nodes using degree centrality algorithm
        """
        print(f"Selecting seed nodes using degree algorithm (k={k})...")
        degrees = [(node, self.graph.degree(node)) for node in self.graph.nodes()]
        degrees.sort(key=lambda x: x[1], reverse=True)
        seeds = [node for node, _ in degrees[:min(k, len(degrees))]]
        spread = self.evaluate(seeds)
        return spread, seeds

    def _solve_random(self, k):
        """
        Select k seed nodes using random algorithm
        """
        print(f"Selecting seed nodes using random algorithm (k={k})...")
        seeds = random.sample(list(self.graph.nodes()), min(k, len(self.graph.nodes())))
        spread = self.evaluate(seeds)
        return spread, seeds

    def evaluate(self, seeds):
        """
        Evaluate the propagation range of given seed nodes
        
        Args:
        - seeds: List of seed nodes
        
        Returns:
        - Propagation range (number of affected nodes)
        """
        try:
            if self.model_type in ['IC', 'LT']:
                if hasattr(self.model, 'propagate'):
                    if hasattr(self.model, 'reset'):
                        self.model.reset()
                    result = self.model.propagate(seeds)
                elif hasattr(self.model, 'simulate'):
                    result = self.model.simulate(seeds)
                else:
                    result = self.model(seeds)
            else:
                kwargs = {}
                if self.model_type == 'SI':
                    kwargs = {
                        'beta': self.model.beta,
                        'N': self.model.N,
                        'I0': len(seeds),
                        't_end': self.model.t_span[1],
                        't_steps': len(self.model.t_eval)
                    }
                    self.model = SI(**kwargs)
                elif self.model_type == 'SIR':
                    kwargs = {
                        'beta': self.model.beta,
                        'gamma': self.model.gamma,
                        'N': self.model.N,
                        'I0': len(seeds),
                        'R0': self.model.R0,
                        't_end': self.model.t_span[1],
                        't_steps': len(self.model.t_eval)
                    }
                    self.model = SIR(**kwargs)
                elif self.model_type == 'SEIR':
                    kwargs = {
                        'beta': getattr(self.model, 'beta', 0.3),
                        'sigma': getattr(self.model, 'sigma', 0.2),
                        'gamma': getattr(self.model, 'gamma', 0.1),
                        'N': getattr(self.model, 'N', self.graph.number_of_nodes()),
                        'E0': getattr(self.model, 'E0', 0),
                        'I0': len(seeds),
                        'R0': getattr(self.model, 'R0', 0),
                        't_end': getattr(self.model, 't_span', (0, 10))[1],
                        't_steps': len(getattr(self.model, 't_eval', range(10)))
                    }
                    self.model = SEIR(**kwargs)
                if hasattr(self.model, 'run'):
                    result = self.model.run()
                elif hasattr(self.model, 'simulate'):
                    result = self.model.simulate()
                else:
                    result = None

            if isinstance(result, dict):
                for key in ['infected_count', 'total_infected', 'spread', 'influence', 'affected_size']:
                    if key in result and isinstance(result[key], (int, float)):
                        return result[key]
                for key in ['infected', 'activated_nodes', 'affected', 'nodes']:
                    if key in result and hasattr(result[key], '__len__'):
                        return len(result[key])
                if 'final_counts' in result:
                    return sum(result['final_counts'].values()) - result['final_counts'].get('S', 0)
                if hasattr(self.model, 'results') and self.model.results is not None:
                    if self.model_type == 'SI' and 'I' in self.model.results:
                        return self.model.results['I'][-1]
                    elif self.model_type == 'SIR' and 'I' in self.model.results and 'R' in self.model.results:
                        return self.model.results['I'][-1] + self.model.results['R'][-1]
                return len(seeds)
            elif isinstance(result, (int, float)):
                return result
            elif isinstance(result, (list, set)):
                return len(result)
            elif self.model_type in ['SI', 'SIR', 'SEIR'] and hasattr(self.model, 'results') and self.model.results is not None:
                if self.model_type == 'SI' and 'I' in self.model.results:
                    return self.model.results['I'][-1]
                elif self.model_type == 'SIR' and 'I' in self.model.results and 'R' in self.model.results:
                    return self.model.results['I'][-1] + self.model.results['R'][-1]
            return len(seeds)
        except Exception as e:
            print(f"Error processing evaluation result: {str(e)}")
            return len(seeds)