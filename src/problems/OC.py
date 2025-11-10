"""
Opinion Consensus (OC) Problem
The opinion consensus problem studies how node opinions gradually reach consensus through interactions in networks
"""

import sys
import os
import numpy as np
import random
from scipy import stats
import networkx as nx

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.nets.nets import create_network
from src.models.DeGroot import DeGrootModel
from src.models.DeffuantWeisbuch import DeffuantWeisbuchModel

class OCProblem:
    def __init__(self, model_type='DeGroot', network_type=None, network_params=None, algorithm='none'):
        """
        Initialize the Opinion Consensus Problem
        
        Parameters:
            model_type: Type of opinion dynamics model to use ('DeGroot' or 'DW')
            network_type: Network type if auto-creating a network
            network_params: Parameters required for network creation
            algorithm: Intervention strategy algorithm, supports 'none'(no intervention), 'greedy', 'degree'(degree centrality), 'random'
        """
        self.model_type = model_type
        self.network_type = network_type
        self.network_params = network_params or {}

        if algorithm not in ['none', 'greedy', 'degree', 'random']:
            raise ValueError(f"Unsupported algorithm: {algorithm}. Supported algorithms: 'none', 'greedy', 'degree', 'random'")
        self.algorithm = algorithm

        self.graph = None
        if self.network_type:
            self.graph = create_network(self.network_type, **self.network_params)
            
        # Define strategy mappings
        self.strategies = {
            'opinion_leader_guidance': self._opinion_leader_guidance,
            'core_node_anchoring': self._core_node_anchoring,
            'extreme_opinion_correction': self._extreme_opinion_correction,
            'natural_evolution': self._natural_evolution
        }
        
        # Define opinion distribution generators
        self.opinion_distributions = {
            'polarized': self._generate_polarized_opinions,
            'multimodal': self._generate_multimodal_opinions,
            'uniform': self._generate_uniform_opinions,
            'default': self._generate_initial_opinions
        }
        
        # Define consensus evaluation standards
        self.consensus_standards = {
            'strict': self._evaluate_strict_consensus,
            'approximate': self._evaluate_approximate_consensus,
            'clustered': self._evaluate_clustered_consensus
        }
    
    def _initialize_model(self, G, initial_opinions, **kwargs):
        """
        Initialize opinion dynamics model
        
        Parameters:
            G: Network topology graph
            initial_opinions: Array of initial opinions
            **kwargs: Model-specific parameters
        
        Returns:
            Initialized model instance
        """
        if self.model_type == 'DeGroot':
            max_iter = kwargs.get('max_iter', 100)
            tol = kwargs.get('tol', 1e-6)
            alpha_self = kwargs.get('alpha_self', None)
            random_state = kwargs.get('random_state', None)
            
            model = DeGrootModel(
                G, 
                initial_opinions=initial_opinions, 
                max_iter=max_iter, 
                tol=tol, 
                alpha_self=alpha_self,
                random_state=random_state
            )
        elif self.model_type == 'DW':
            epsilon = kwargs.get('epsilon', 0.3)
            mu = kwargs.get('mu', 0.2)
            max_iter = kwargs.get('max_iter', 1000)
            random_state = kwargs.get('random_state', None)

            model = DeffuantWeisbuchModel(
                G, 
                epsilon=epsilon, 
                mu=mu, 
                initial_opinions=initial_opinions, 
                max_iter=max_iter,
                random_state=random_state
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        return model
    
    def _generate_initial_opinions(self, n_nodes, opinion_range=[-1, 1], random_state=None):
        """
        Generate random initial opinions
        
        Parameters:
            n_nodes: Number of nodes
            opinion_range: Range of opinions
            random_state: Random seed
        
        Returns:
            Array of initial opinions
        """
        rng = np.random.default_rng(random_state)
        if opinion_range == [-1, 1]:
            return rng.uniform(-1, 1, n_nodes)
        elif opinion_range == [0, 1]:
            return rng.uniform(0, 1, n_nodes)
        else:
            return rng.uniform(opinion_range[0], opinion_range[1], n_nodes)
    
    def _generate_polarized_opinions(self, n_nodes, random_state=None):
        """Generate polarized opinion distribution"""
        rng = np.random.default_rng(random_state)
        opinions = rng.choice([-1.0, 1.0], size=n_nodes, p=[0.5, 0.5])
        return opinions
    
    def _generate_multimodal_opinions(self, n_nodes, random_state=None):
        """Generate multimodal opinion distribution"""
        rng = np.random.default_rng(random_state)
        opinions = rng.choice([-1.0, 0.0, 1.0], size=n_nodes, p=[0.33, 0.34, 0.33])
        return opinions


    def _generate_uniform_opinions(self, n_nodes, random_state=None):
        """Generate approximately uniform opinion distribution"""
        rng = np.random.default_rng(random_state)
        opinions = rng.uniform(-1, 1, n_nodes)
        return opinions
    
    def _opinion_leader_guidance(self, G, initial_opinions, **kwargs):
        """Opinion leader guidance strategy"""
        # Identify opinion leaders (nodes with highest degree centrality)
        leaders_count = kwargs.get('leaders_count', 5)
        degrees = dict(G.degree())
        sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
        leader_nodes = [node for node, _ in sorted_nodes[:leaders_count]]
        
        mean_opinion = np.mean(initial_opinions)
        adjusted_opinions = initial_opinions.copy()
        for node in leader_nodes:
            adjusted_opinions[node] = adjusted_opinions[node] * 0.8 + mean_opinion * 0.2
        
        return adjusted_opinions
    
    def _core_node_anchoring(self, G, initial_opinions, **kwargs):
        """Core node anchoring strategy"""
        # Select core nodes (nodes with highest betweenness centrality)
        anchors_count = kwargs.get('anchors_count', 5)
        betweenness = nx.betweenness_centrality(G, normalized=True)
        sorted_nodes = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)
        anchor_nodes = [node for node, _ in sorted_nodes[:anchors_count]]
        
        mean_opinion = np.mean(initial_opinions)
        adjusted_opinions = initial_opinions.copy()
        for node in anchor_nodes:
            adjusted_opinions[node] = mean_opinion
        
        return adjusted_opinions
    
    def _extreme_opinion_correction(self, G, initial_opinions, **kwargs):
        """Extreme opinion correction strategy"""
        # Identify extreme opinion nodes (deviating more than 1.5 standard deviations from mean)
        mean_opinion = np.mean(initial_opinions)
        std_opinion = np.std(initial_opinions)
        extreme_threshold = kwargs.get('extreme_threshold', 1.5)
        
        adjusted_opinions = initial_opinions.copy()
        for i, opinion in enumerate(initial_opinions):
            if abs(opinion - mean_opinion) > extreme_threshold * std_opinion:
                adjusted_opinions[i] = adjusted_opinions[i] * 0.7 + mean_opinion * 0.3
        
        return adjusted_opinions
    
    def _natural_evolution(self, G, initial_opinions, **kwargs):
        """Natural evolution (baseline strategy)"""
        return initial_opinions.copy()
    
    def _evaluate_strict_consensus(self, opinions):
        """Strict consensus (standard deviation < 0.05)"""
        std_dev = np.std(opinions)
        return std_dev < 0.05
    
    def _evaluate_approximate_consensus(self, opinions):
        """Approximate consensus (80% of nodes have opinions in [0.4,0.6])"""
        normalized_opinions = (opinions - np.min(opinions)) / (np.max(opinions) - np.min(opinions) + 1e-9)
        in_range = np.sum((normalized_opinions >= 0.4) & (normalized_opinions <= 0.6))
        return in_range / len(opinions) >= 0.8
    
    def _evaluate_clustered_consensus(self, opinions):
        """Clustered consensus (number of opinion clusters <= 3)"""
        metrics = self.calculate_consensus_metrics(opinions)
        return metrics['clusters'] <= 3
    
    def _modify_network_interaction(self, G, interaction_type, **kwargs):
        """Modify network interaction characteristics"""
        if interaction_type == 'low_trust':
            new_G = G.copy()
            rng = np.random.default_rng(kwargs.get('random_state', None))
            edges_to_remove = rng.choice(list(new_G.edges()), size=int(0.4 * new_G.number_of_edges()), replace=False)
            new_G.remove_edges_from(edges_to_remove)
            return new_G
        elif interaction_type == 'high_frequency':
            new_G = G.copy()
            rng = np.random.default_rng(kwargs.get('random_state', None))
            nodes = list(new_G.nodes())
            existing_edges = set(new_G.edges())
            non_edges = [(u, v) for u in nodes for v in nodes if u < v and (u, v) not in existing_edges]
            edges_to_add = rng.choice(non_edges, size=int(0.2 * new_G.number_of_edges()), replace=False) if non_edges else []
            new_G.add_edges_from(edges_to_add)
            return new_G
        else:
            return G.copy()
    
    def _apply_scenario(self, opinions, scenario_name, step=0, random_state=None):
        """Apply specific scenario constraints"""
        if scenario_name == 'noise':
            noise_ratio = 0.1
            rng = np.random.default_rng(random_state + step)
            noisy_opinions = opinions.copy()
            noise_nodes = rng.choice(len(opinions), size=int(noise_ratio * len(opinions)), replace=False)
            for node in noise_nodes:
                noisy_opinions[node] += rng.uniform(-0.2, 0.2)
            return noisy_opinions
        elif scenario_name == 'anti_consensus':
            anti_ratio = 0.2
            rng = np.random.default_rng(random_state + step)
            modified_opinions = opinions.copy()
            anti_nodes = rng.choice(len(opinions), size=int(anti_ratio * len(opinions)), replace=False)
            for node in anti_nodes:
                if modified_opinions[node] >= 0:
                    modified_opinions[node] = 1.0
                else:
                    modified_opinions[node] = -1.0
            return modified_opinions
        else:
            return opinions.copy()
    
    def apply_strategy(self, strategy_name, G, initial_opinions, **kwargs):
        """
        Apply a specific consensus promotion strategy
        
        Parameters:
            strategy_name: Name of the strategy
            G: Network topology graph
            initial_opinions: Array of initial opinions
            **kwargs: Strategy-specific parameters
        
        Returns:
            Adjusted array of opinions
        """
        if strategy_name in self.strategies:
            return self.strategies[strategy_name](G, initial_opinions, **kwargs)
        else:
            raise ValueError(f"Unsupported strategy: {strategy_name}")
    
    def generate_opinion_distribution(self, distribution_type, n_nodes, **kwargs):
        """
        Generate initial opinions with specific distribution
        
        Parameters:
            distribution_type: Type of distribution
            n_nodes: Number of nodes
            **kwargs: Distribution-specific parameters
        
        Returns:
            Array of initial opinions
        """
        if distribution_type in self.opinion_distributions:
            return self.opinion_distributions[distribution_type](n_nodes, **kwargs)
        else:
            return self._generate_initial_opinions(n_nodes, **kwargs)
    
    def modify_network(self, interaction_type, G, **kwargs):
        """
        Modify network interaction characteristics
        
        Parameters:
            interaction_type: Type of interaction
            G: Original network
            **kwargs: Modification parameters
        
        Returns:
            Modified network
        """
        return self._modify_network_interaction(G, interaction_type, **kwargs)
    
    def evaluate_consensus(self, consensus_type, opinions):
        """
        Evaluate different types of consensus states
        
        Parameters:
            consensus_type: Type of consensus
            opinions: Array of opinions
        
        Returns:
            Consensus evaluation result
        """
        if consensus_type in self.consensus_standards:
            return self.consensus_standards[consensus_type](opinions)
        else:
            raise ValueError(f"Unsupported consensus type: {consensus_type}")
    
    def calculate_statistics(self, data_dict, categories, max_steps):
        """
        Calculate statistics and confidence intervals
        
        Parameters:
            data_dict: Dictionary of data
            categories: List of categories
            max_steps: Maximum number of steps
        
        Returns:
            Tuple of (mean_data, ci_lower_data, ci_upper_data)
        """
        mean_data = {}
        ci_lower_data = {}
        ci_upper_data = {}
        
        for category in categories:
            mean_data[category] = []
            ci_lower_data[category] = []
            ci_upper_data[category] = []
            
            for step in range(max_steps + 1):
                if step in data_dict[category] and len(data_dict[category][step]) > 0:
                    data = data_dict[category][step]
                    mean = np.mean(data)
                    sem = stats.sem(data)
                    ci = sem * stats.t.ppf((1 + 0.95) / 2, len(data) - 1) 
                    
                    mean_data[category].append(mean)
                    ci_lower_data[category].append(max(0, mean - ci))
                    ci_upper_data[category].append(min(1, mean + ci))
                else:
                    mean_data[category].append(0)
                    ci_lower_data[category].append(0)
                    ci_upper_data[category].append(0)
        
        return mean_data, ci_lower_data, ci_upper_data
    
    def _solve_greedy(self, G, n_nodes, target_opinion, initial_opinions, **kwargs):
        """
        Select k strategy nodes using greedy algorithm
        
        Parameters:
            G: Network topology graph
            n_nodes: Number of nodes
            target_opinion: Target opinion value
            initial_opinions: Array of initial opinions
            **kwargs: Additional parameters
            
        Returns:
            List of selected strategy nodes
        """
        k = kwargs.get('k', 5)
        print(f"Selecting strategy nodes using greedy algorithm (k={k})...")
        
        seeds = []
        candidates = list(G.nodes())
        
        def evaluate_influence(node, current_seeds, initial_opinions, G, **kwargs):
            temp_opinions = initial_opinions.copy()
            for seed_node in current_seeds + [node]:
                temp_opinions[seed_node] = target_opinion
            
            temp_model = self._initialize_model(G, temp_opinions, **kwargs)
            
            if self.model_type == 'DeGroot':
                opinions = temp_opinions.copy()
                for _ in range(5):
                    opinions = temp_model.trust_matrix @ opinions
                return -np.mean(np.abs(opinions - target_opinion))
            else:
                for _ in range(5):
                    temp_model.step()
                return -np.mean(np.abs(temp_model.opinions - target_opinion))
        
        for _ in range(min(k, n_nodes)):
            best_influence = -float('inf')
            best_node = None
            
            for node in candidates:
                current_influence = evaluate_influence(node, seeds, initial_opinions, G, **kwargs)
                
                if current_influence > best_influence:
                    best_influence = current_influence
                    best_node = node
            
            if best_node is not None:
                seeds.append(best_node)
                candidates.remove(best_node)
        
        return seeds
    
    def _solve_degree(self, G, **kwargs):
        """
        Select k strategy nodes using degree centrality algorithm
        
        Parameters:
            G: Network topology graph
            **kwargs: Additional parameters
            
        Returns:
            List of selected strategy nodes
        """
        k = kwargs.get('k', 5)
        print(f"Selecting strategy nodes using degree algorithm (k={k})...")

        degrees = [(node, G.degree(node)) for node in G.nodes()]
        degrees.sort(key=lambda x: x[1], reverse=True)
        return [node for node, _ in degrees[:min(k, len(degrees))]]
    
    def _solve_random(self, G, **kwargs):
        """
        Select k strategy nodes using random algorithm
        
        Parameters:
            G: Network topology graph
            **kwargs: Additional parameters
            
        Returns:
            List of selected strategy nodes
        """
        k = kwargs.get('k', 5)
        print(f"Selecting strategy nodes using random algorithm (k={k})...")
        return random.sample(list(G.nodes()), min(k, G.number_of_nodes()))
    
    def solve(self, G=None, initial_opinions=None, strategy_name=None, scenario_name=None, **kwargs):
        """
        Solve the opinion consensus problem, supporting opinion intervention strategies and scenario constraints

        Parameters:
            G: Network topology graph, uses initialized network if None
            initial_opinions: Initial opinions of nodes, randomly generated if None
            strategy_name: Strategy name (optional)
            scenario_name: Scenario name (optional)
            **kwargs: Additional parameters, including:
                - k: Number of strategy nodes, default is 5
                - target_opinion: Target opinion value, default is 0
                - apply_strategy: Whether to apply strategy, default is True
                - max_iter: Maximum number of iterations
                - random_state: Random seed
        
        Returns:
            dict: Result dictionary containing opinion evolution process and final state
        """
        graph = G if G is not None else self.graph
        if graph is None:
            raise ValueError("Network must be provided or specified during initialization")
        
        n_nodes = graph.number_of_nodes()
        
        if initial_opinions is None:
            if self.model_type == 'DeGroot':
                initial_opinions = self._generate_initial_opinions(n_nodes, [-1, 1])
            else:
                initial_opinions = self._generate_initial_opinions(n_nodes, [0, 1])
        else:
            if len(initial_opinions) != n_nodes:
                raise ValueError(f"Number of initial opinions ({len(initial_opinions)}) must match number of nodes ({n_nodes})")
        
        original_initial_opinions = initial_opinions.copy()
        
        strategy_nodes = []
        apply_strategy = kwargs.get('apply_strategy', True)
        target_opinion = kwargs.get('c', 0)
        
        if apply_strategy and self.algorithm != 'none':
            if self.algorithm == 'greedy':
                strategy_nodes = self._solve_greedy(graph, n_nodes, target_opinion, initial_opinions, **kwargs)
            elif self.algorithm == 'degree':
                strategy_nodes = self._solve_degree(graph, **kwargs)
            elif self.algorithm == 'random':
                strategy_nodes = self._solve_random(graph, **kwargs)

            for node in strategy_nodes:
                initial_opinions[node] = target_opinion

            #print(f"Applied strategy '{self.algorithm}', set opinions of {len(strategy_nodes)} strategy nodes to {target_opinion}")

        # Simulation process with scenario constraints
        if scenario_name and scenario_name != 'standard':
            max_iter = kwargs.get('max_iter', 100)
            random_state = kwargs.get('random_state', None)
            tol = kwargs.get('tol', 1e-6)
            
            temp_model = self._initialize_model(graph, initial_opinions, **kwargs)
            
            opinions_history = []
            current_opinions = initial_opinions.copy()
            opinions_history.append(current_opinions.copy())
            converged = False
            
            for step in range(max_iter):
                current_opinions = self._apply_scenario(current_opinions, scenario_name, step, random_state)
                
                if self.model_type == 'DeGroot' and hasattr(temp_model, 'trust_matrix'):
                    next_opinions = temp_model.trust_matrix @ current_opinions
                else:
                    next_opinions = np.zeros_like(current_opinions)
                    for node in graph.nodes():
                        neighbors = list(graph.neighbors(node))
                        if neighbors:
                            next_opinions[node] = np.mean([current_opinions[n] for n in neighbors])
                        else:
                            next_opinions[node] = current_opinions[node]
                
                if np.linalg.norm(next_opinions - current_opinions) < tol:
                    converged = True
                    break
                
                current_opinions = next_opinions
                opinions_history.append(current_opinions.copy())
            
            model = temp_model
            model.opinions_history = opinions_history
            model.converged = converged
            model.opinions = current_opinions
        else:
            model = self._initialize_model(graph, initial_opinions, **kwargs)
            
            if self.model_type == 'DeGroot':
                opinions_history = []
                current_opinions = model.initial_opinions.copy()
                opinions_history.append(current_opinions.copy())
                
                for _ in range(model.max_iter):
                    next_opinions = model.trust_matrix @ current_opinions

                    if np.linalg.norm(next_opinions - current_opinions) < model.tol:
                        model.converged = True
                        break

                    current_opinions = next_opinions
                    opinions_history.append(current_opinions.copy())

                model.opinions_history = opinions_history
            else:
                for _ in range(model.max_iter):
                    model.step()
                
        # Calculate strategy effectiveness metrics
        strategy_effect = None
        if apply_strategy and self.algorithm != 'none':
            final_opinions = model.opinions if hasattr(model, 'opinions') else model.initial_opinions
            avg_distance = np.mean(np.abs(final_opinions - target_opinion))
            opinion_variance = np.var(final_opinions)
            influence_size = sum(len(list(graph.neighbors(node))) for node in strategy_nodes)
            
            strategy_effect = {
                'avg_distance_to_target': avg_distance,
                'opinion_variance': opinion_variance,
                'strategy_nodes_count': len(strategy_nodes),
                'total_influence_size': influence_size
            }
        
        return {
            'model': model,
            'initial_opinions': original_initial_opinions,
            'modified_initial_opinions': initial_opinions,
            'final_opinions': model.opinions if hasattr(model, 'opinions') else model.initial_opinions,
            'opinions_history': model.opinions_history,
            'converged': model.converged if hasattr(model, 'converged') else False,
            'n_iterations': len(model.opinions_history) - 1 if self.model_type == 'DeGroot' else model.max_iter,
            'model_type': self.model_type,
            'network_type': self.network_type,
            'algorithm': self.algorithm,
            'strategy_nodes': strategy_nodes,
            'strategy_effect': strategy_effect
        }
    
    def calculate_consensus_metrics(self, opinions):
        """
        Calculate opinion consensus metrics
        
        Parameters:
            opinions: Array of opinions
        
        Returns:
            dict: Dictionary containing various consensus metrics
        """
        std_dev = np.std(opinions)
        mean = np.mean(opinions)
        cv = std_dev / mean if abs(mean) > 1e-9 else 0.0
        max_min_diff = np.max(opinions) - np.min(opinions)
        clusters = 0
        if len(opinions) > 0:
            sorted_opinions = np.sort(opinions)
            clusters = 1
            threshold = std_dev / 2
            for i in range(1, len(sorted_opinions)):
                if sorted_opinions[i] - sorted_opinions[i-1] > threshold:
                    clusters += 1

        return {
            'std_dev': std_dev,
            'cv': cv,
            'max_min_diff': max_min_diff,
            'clusters': clusters,
            'mean_opinion': mean
        }
