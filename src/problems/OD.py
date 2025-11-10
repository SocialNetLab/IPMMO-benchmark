"""
Opinion Diversity Problem
The opinion diversity problem aims to study how to maintain or promote the diversity of node opinions in networks
"""

import os
import sys
import random
import numpy as np
import networkx as nx

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models.DeGroot import DeGrootModel
from src.models.DeffuantWeisbuch import DeffuantWeisbuchModel
from src.nets.nets import create_network


# Strategy implementation functions
def opinion_injection_strategy(G, initial_opinions, **kwargs):
    """Opinion Injection Strategy"""
    injection_rate = kwargs.get('injection_rate', 0.05)
    injection_steps = kwargs.get('injection_steps', [5, 15, 25])
    current_step = kwargs.get('current_step', 0)
    
    if current_step in injection_steps:
        new_opinions = initial_opinions.copy()
        num_injections = max(1, int(len(initial_opinions) * injection_rate))
        injection_nodes = np.random.choice(range(len(initial_opinions)), size=num_injections, replace=False)
        mean_opinion = np.mean(initial_opinions)
        for node in injection_nodes:
            if initial_opinions[node] > mean_opinion:
                new_opinions[node] = np.random.uniform(min(initial_opinions), mean_opinion - 0.1)
            else:
                new_opinions[node] = np.random.uniform(mean_opinion + 0.1, max(initial_opinions))
        
        return new_opinions
    
    return initial_opinions.copy()

def differential_weight_strategy(G, initial_opinions, **kwargs):
    """Differential Weight Strategy"""
    top_percentile = kwargs.get('top_percentile', 0.8)
    bottom_percentile = kwargs.get('bottom_percentile', 0.2)
    weight_factor = kwargs.get('weight_factor', 1.5)
    opinions = np.array(initial_opinions)
    top_threshold = np.percentile(opinions, top_percentile * 100)
    bottom_threshold = np.percentile(opinions, bottom_percentile * 100)
    minority_nodes = [i for i, op in enumerate(opinions) if op < bottom_threshold or op > top_threshold]
    node_weights = {i: weight_factor if i in minority_nodes else 1.0 for i in range(len(initial_opinions))}
    
    return initial_opinions.copy(), node_weights

def extreme_opinion_buffering(G, initial_opinions, **kwargs):
    """Extreme Opinion Buffering Strategy"""
    extreme_threshold = kwargs.get('extreme_threshold', 1.5)
    buffer_factor = kwargs.get('buffer_factor', 0.5)
    mean_opinion = np.mean(initial_opinions)
    std_opinion = np.std(initial_opinions)
    adjusted_opinions = initial_opinions.copy()
    for i, opinion in enumerate(initial_opinions):
        if abs(opinion - mean_opinion) > extreme_threshold * std_opinion:
            adjusted_opinions[i] = mean_opinion + (opinion - mean_opinion) * buffer_factor
    
    return adjusted_opinions

def interaction_range_limiting(G, initial_opinions, **kwargs):
    """Interaction Range Limiting Strategy"""
    min_diff = kwargs.get('min_diff', 0.2) 
    max_diff = kwargs.get('max_diff', 0.8)
    interaction_params = {'min_diff': min_diff, 'max_diff': max_diff}
    
    return initial_opinions.copy(), interaction_params

def diversity_threshold_feedback(G, initial_opinions, **kwargs):
    """Diversity Threshold Feedback Strategy"""
    low_threshold = kwargs.get('low_threshold', 0.3)
    high_threshold = kwargs.get('high_threshold', 0.7)
    current_diversity = kwargs.get('current_diversity', None) 
    
    if current_diversity is not None:
        if current_diversity < low_threshold:
            return initial_opinions.copy(), {'min_diff': 0.1, 'max_diff': 0.9}
        elif current_diversity > high_threshold:
            return initial_opinions.copy(), {'min_diff': 0.3, 'max_diff': 0.7}
    
    return initial_opinions.copy(), {'min_diff': 0.2, 'max_diff': 0.8}

def natural_evolution_strategy(G, initial_opinions, **kwargs):
    """Natural Evolution Strategy (Baseline)"""
    return initial_opinions.copy()

def random_perturbation_strategy(G, initial_opinions, **kwargs):
    """Random Perturbation Strategy (Control)"""
    perturbation_rate = kwargs.get('perturbation_rate', 0.05)
    perturbation_magnitude = kwargs.get('perturbation_magnitude', 0.2)
    perturbed_opinions = initial_opinions.copy()
    num_perturbations = max(1, int(len(initial_opinions) * perturbation_rate))
    perturbation_nodes = np.random.choice(range(len(initial_opinions)), size=num_perturbations, replace=False)
    
    for node in perturbation_nodes:
        perturbation = np.random.uniform(-perturbation_magnitude, perturbation_magnitude)
        perturbed_opinions[node] = max(-1, min(1, perturbed_opinions[node] + perturbation))
    
    return perturbed_opinions

# Define opinion distribution generation functions
def generate_polarized_opinions(n, seed=None):
    """Generate highly polarized initial opinion distribution"""
    rng = np.random.default_rng(seed)
    # 80%的节点在两个极端
    opinions = np.zeros(n)
    neg_nodes = rng.choice(range(n), size=int(n * 0.4), replace=False)
    opinions[neg_nodes] = rng.uniform(-1, -0.7, size=len(neg_nodes))
    pos_nodes = rng.choice([i for i in range(n) if i not in neg_nodes], 
                           size=int(n * 0.4), replace=False)
    opinions[pos_nodes] = rng.uniform(0.7, 1, size=len(pos_nodes))
    mid_nodes = [i for i in range(n) if i not in neg_nodes and i not in pos_nodes]
    opinions[mid_nodes] = rng.uniform(-0.3, 0.3, size=len(mid_nodes))
    return opinions

def generate_low_diversity_opinions(n, seed=None):
    """Generate low diversity initial opinion distribution"""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.4, 0.6, n)

def generate_multimodal_opinions(n, seed=None):
    """Generate multimodal initial opinion distribution"""
    rng = np.random.default_rng(seed)
    opinions = np.zeros(n)
    peak_prob = [0.3, 0.4, 0.3]  # 各峰比例
    peak_centers = [-0.7, 0, 0.7]  # 峰中心
    
    for i in range(n):
        peak_idx = rng.choice(range(3), p=peak_prob)
        opinions[i] = rng.normal(peak_centers[peak_idx], 0.1)  # 每个峰有小的方差
    
    opinions = np.clip(opinions, -1, 1)
    return opinions

# Define interaction preference generation functions
def create_homophilic_graph(G, preference_factor=0.8):
    """Create homophilic preference network"""
    nx.set_edge_attributes(G, 1.0, 'original_weight')
    return G, {'preference_type': 'homophilic', 'factor': preference_factor}

def create_heterophilic_graph(G, preference_factor=0.8):
    """Create heterophilic preference network"""
    nx.set_edge_attributes(G, 1.0, 'original_weight')
    return G, {'preference_type': 'heterophilic', 'factor': preference_factor}

def calculate_mean_and_ci(data_dict, max_steps):
    """Calculate mean entropy values and confidence intervals for each configuration"""
    from scipy import stats
    
    mean_data = {}
    ci_lower = {}
    ci_upper = {}
    
    for key in data_dict:
        mean_data[key] = []
        ci_lower[key] = []
        ci_upper[key] = []
        
        for step in range(max_steps + 1):
            if step in data_dict[key] and len(data_dict[key][step]) > 0:
                data = data_dict[key][step]
                mean = np.mean(data)
                sem = stats.sem(data)
                ci = sem * stats.t.ppf((1 + 0.95) / 2, len(data) - 1)
                
                mean_data[key].append(mean)
                ci_lower[key].append(mean - ci)
                ci_upper[key].append(mean + ci)
            else:
                mean_data[key].append(0)
                ci_lower[key].append(0)
                ci_upper[key].append(0)
    
    return mean_data, ci_lower, ci_upper

# Strategy mapping dictionary
STRATEGIES = {
    'Opinion Injection': opinion_injection_strategy,
    'Differential Weight': differential_weight_strategy,
    'Extreme Opinion Buffering': extreme_opinion_buffering,
    'Interaction Range Limiting': interaction_range_limiting,
    'Diversity Threshold Feedback': diversity_threshold_feedback,
    'Natural Evolution': natural_evolution_strategy,
    'Random Perturbation': random_perturbation_strategy
}

# Algorithm mapping dictionary
ALGORITHM_MAP = {
    'Opinion Injection': 'degree',  # Opinion leader guidance - Using degree centrality to select nodes
    'Differential Weight': 'greedy',  # Core node anchoring - Using greedy selection for extreme nodes
    'Extreme Opinion Buffering': 'random',  # Extreme opinion correction - Random node selection
    'Interaction Range Limiting': 'none',  # Natural evolution - No strategy
    'Diversity Threshold Feedback': 'degree',  # Diversity threshold feedback - Using degree centrality
    'Natural Evolution': 'none',  # Natural evolution - No strategy
    'Random Perturbation': 'random'  # Random perturbation - Random node selection
}

class ODProblem:
    def __init__(self, algorithm=None, k=None, strategy_params=None):
        """
        Initialize opinion diversity problem
        
        Parameters:
        algorithm: Node selection algorithm, options: 'none'/'greedy'/'degree'/'random', default: 'none' (no strategy)
        k: Number of strategy nodes, used when algorithm is not 'none'
        strategy_params: Dictionary of strategy-related parameters, containing:
            - opinion_threshold: Threshold to determine if an opinion is extreme, default: 0.5
            - extreme_opinion_base: Base value to convert moderate opinions to extreme opinions, default: 0.7
            - extreme_opinion_random: Random adjustment range for extreme opinions, default: 0.3
            - opinion_boost: Enhancement magnitude for existing extreme opinions, default: 0.2
        """
        self.algorithm = algorithm if algorithm is not None else 'none'
        self.k = k if k is not None else 0
        
        # Set strategy parameters
        default_params = {
            'opinion_threshold': 0.5,       # Threshold to determine if an opinion is extreme
            'extreme_opinion_base': 0.7,    # Base value to convert moderate opinions to extreme opinions
            'extreme_opinion_random': 0.3,  # Random adjustment range for extreme opinions
            'opinion_boost': 0.2            # Enhancement magnitude for existing extreme opinions
        }
        
        self.strategy_params = default_params.copy()
        if strategy_params is not None:
            self.strategy_params.update(strategy_params)

    def create_network(self, network_type, **network_params):
        """Create network of specified type
        
        Parameters:
        network_type: Network type ('regular', 'small_world', 'scale_free', 'random', 'real')
        **network_params: Network-specific parameters
        
        Returns:
        networkx graph object
        """
        return create_network(network_type, **network_params)

    def create_model(self, model_type, G, **model_params):
        """Create opinion dynamics model of specified type
        
        Parameters:
        model_type: Model type ('degroot', 'dw')
        G: Network topology graph
        **model_params: Model-specific parameters
        
        Returns:
        Opinion dynamics model instance
        """
        if model_type == 'degroot':
            return DeGrootModel(G, **model_params)
        elif model_type == 'dw':
            return DeffuantWeisbuchModel(G, **model_params)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    def calculate_diversity_metrics(self, opinions):
        """Calculate multiple metrics for opinion diversity
        
        Parameters:
        opinions: Array of current opinions for all nodes
        
        Returns:
        Dictionary containing multiple diversity metrics
        """
        std_dev = np.std(opinions)
        mean_opinion = np.mean(opinions)
        coeff_var = std_dev / mean_opinion if mean_opinion != 0 else 0
        
        bins = np.linspace(min(opinions), max(opinions), 20)
        hist, _ = np.histogram(opinions, bins=bins, density=True)
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        
        max_variance = (max(opinions) - min(opinions))**2 / 12
        polarization = 1 - (std_dev**2 / max_variance) if max_variance > 0 else 0
        
        dist_matrix = np.abs(np.subtract.outer(opinions, opinions))
        dispersion = np.mean(dist_matrix)
        
        return {
            'standard_deviation': std_dev,
            'coefficient_of_variation': coeff_var,
            'entropy': entropy,
            'polarization': polarization,
            'dispersion': dispersion
        }

    def simulate_opinion_evolution(self, model, n_steps):
        """Simulate opinion evolution process
        
        Parameters:
        model: Opinion dynamics model instance
        n_steps: Number of evolution steps
        
        Returns:
        History of all nodes' opinions and diversity metrics during evolution
        """
        opinion_history = []
        diversity_history = []
        
        if isinstance(model, DeGrootModel):
            model.simulate()
            opinion_history = [op.copy() for op in model.opinions_history]
            diversity_history = [self.calculate_diversity_metrics(op) for op in opinion_history]
        else:
            if hasattr(model, 'opinions'):
                current_opinions = model.opinions.copy()
            elif hasattr(model, 'current_opinions'):
                current_opinions = model.current_opinions.copy()
            elif hasattr(model, 'initial_opinions'):
                current_opinions = model.initial_opinions.copy()
            else:
                raise AttributeError(f"Unable to retrieve initial opinions from model {type(model)}")

            opinion_history.append(current_opinions.copy())
            diversity_history.append(self.calculate_diversity_metrics(current_opinions))

            for step in range(n_steps):
                if hasattr(model, 'step'):
                    model.step()
                elif hasattr(model, 'update'):
                    model.update()
                else:
                    if not hasattr(model, 'simulate'):
                        raise AttributeError(f"Model {type(model)} has no step, update, or simulate method")
                    break

                if hasattr(model, 'opinions'):
                    current_opinions = model.opinions.copy()
                elif hasattr(model, 'current_opinions'):
                    current_opinions = model.current_opinions.copy()
                else:
                    raise AttributeError(f"Unable to retrieve updated opinions from model {type(model)}")

                opinion_history.append(current_opinions.copy())
                diversity_history.append(self.calculate_diversity_metrics(current_opinions))

        return opinion_history, diversity_history

    def _select_strategy_nodes(self, algorithm, k, G, initial_opinions):
        """Select strategy nodes based on algorithm"""
        if algorithm == 'none' or k <= 0:
            return []
        
        n = G.number_of_nodes()
        k = min(k, n)
        
        if algorithm == 'degree':
            degrees = dict(G.degree())
            return sorted(degrees, key=degrees.get, reverse=True)[:k]
        elif algorithm == 'greedy':
            selected_nodes = []
            remaining_nodes = set(range(G.number_of_nodes()))
            
            for _ in range(k):
                best_node = None
                best_diversity = -float('inf')
                
                for node in remaining_nodes:
                    temp_selected = selected_nodes + [node]
                    temp_opinions = initial_opinions.copy()
                    for n in temp_selected:
                        threshold = self.strategy_params['opinion_threshold']
                        base = self.strategy_params['extreme_opinion_base']
                        rand_range = self.strategy_params['extreme_opinion_random']
                        boost = self.strategy_params['opinion_boost']
                        
                        current_opinion = temp_opinions[n]
                        if abs(current_opinion) < threshold:
                            direction = 1 if random.random() > 0.5 else -1
                            temp_opinions[n] = direction * (base + rand_range * random.random())
                        else:
                            direction = 1 if current_opinion > 0 else -1
                            temp_opinions[n] = direction * (abs(current_opinion) + boost * random.random())
                    temp_opinions = np.clip(temp_opinions, -1, 1)
                    
                    # Evaluate using diversity metrics (using standard deviation as a quick indicator)
                    diversity_metrics = self.calculate_diversity_metrics(temp_opinions)
                    combined_diversity = (diversity_metrics['standard_deviation'] + 
                                         diversity_metrics['entropy'] + 
                                         diversity_metrics['dispersion']) / 3
                    
                    if combined_diversity > best_diversity:
                        best_diversity = combined_diversity
                        best_node = node
                
                if best_node is not None:
                    selected_nodes.append(best_node)
                    remaining_nodes.remove(best_node)
            
            return selected_nodes
        elif algorithm == 'random':
            return random.sample(range(n), k)
        
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}, please use one of 'none'/'greedy'/'degree'/'random'")
    
    def _apply_strategy(self, initial_opinions, strategy_nodes):
        """Apply preliminary strategy to adjust initial opinions"""
        adjusted_opinions = initial_opinions.copy()
        
        threshold = self.strategy_params['opinion_threshold']
        base = self.strategy_params['extreme_opinion_base']
        rand_range = self.strategy_params['extreme_opinion_random']
        boost = self.strategy_params['opinion_boost']

        for node in strategy_nodes:
            current_opinion = adjusted_opinions[node]
            if abs(current_opinion) < threshold:
                direction = 1 if random.random() > 0.5 else -1
                adjusted_opinions[node] = direction * (base + rand_range * random.random())
            else:
                direction = 1 if current_opinion > 0 else -1
                adjusted_opinions[node] = direction * (abs(current_opinion) + boost * random.random())

        adjusted_opinions = np.clip(adjusted_opinions, -1, 1)
        
        return adjusted_opinions
    
    def solve(self, G, initial_opinions, model_type='degroot', n_steps=100, algorithm=None, k=None, strategy_params=None, **model_params):
        """Solve opinion diversity problem

        Parameters:
        G: Network topology graph
        initial_opinions: Initial opinions of nodes
        model_type: Opinion dynamics model type ('degroot', 'dw')
        n_steps: Number of simulation steps
        algorithm: Node selection algorithm, options: 'none'/'greedy'/'degree'/'random', default: self.algorithm
        k: Number of strategy nodes, default: self.k
        strategy_params: Dictionary of strategy parameters, can override those set at initialization
        **model_params: Model-specific parameters

        Returns:
        Dictionary containing evolution history and diversity measurement results
        """
        if strategy_params is not None:
            self.strategy_params.update(strategy_params)
        if G.number_of_nodes() != len(initial_opinions):
            raise ValueError("Network node count does not match initial opinion array length")

        algorithm = algorithm if algorithm is not None else self.algorithm
        k = k if k is not None else self.k

        strategy_nodes = self._select_strategy_nodes(algorithm, k, G, initial_opinions)
        adjusted_opinions = self._apply_strategy(initial_opinions, strategy_nodes)

        model_params['initial_opinions'] = adjusted_opinions
        model = self.create_model(model_type, G, **model_params)

        opinion_history, diversity_history = self.simulate_opinion_evolution(model, n_steps)

        final_diversity = diversity_history[-1]
        
        return {
            'opinion_history': opinion_history,
            'diversity_history': diversity_history,
            'final_diversity': final_diversity,
            'strategy_nodes': strategy_nodes,
            'algorithm': algorithm,
            'k': k
        }
    
    def apply_strategy(self, strategy_name, G, initial_opinions, **kwargs):
        """Apply specified diversity regulation strategy
        
        Parameters:
        strategy_name: Strategy name
        G: Network topology graph
        initial_opinions: Initial opinion array
        **kwargs: Strategy-specific parameters
        
        Returns:
        Opinion array after strategy application, may also contain additional strategy parameters
        """
        if strategy_name not in STRATEGIES:
            raise ValueError(f"Unsupported strategy name: {strategy_name}")
        
        return STRATEGIES[strategy_name](G, initial_opinions, **kwargs)
    
    def generate_opinion_distribution(self, distribution_type, n, seed=None):
        """Generate initial opinion distribution of specified type
        
        Parameters:
        distribution_type: Distribution type ('Polarized', 'Low Diversity', 'Multimodal')
        n: Number of nodes
        seed: Random seed
        
        Returns:
        Opinion array
        """
        if distribution_type == 'Polarized':
            return generate_polarized_opinions(n, seed)
        elif distribution_type == 'Low Diversity':
            return generate_low_diversity_opinions(n, seed)
        elif distribution_type == 'Multimodal':
            return generate_multimodal_opinions(n, seed)
        else:
            raise ValueError(f"Unsupported distribution type: {distribution_type}")
    
    def create_preference_graph(self, G, preference_type, preference_factor=0.8):
        """Create network with specified interaction preferences
        
        Parameters:
        G: Original network topology graph
        preference_type: Preference type ('Homophilic', 'Heterophilic', 'Neutral')
        preference_factor: Preference factor
        
        Returns:
        Processed network and preference parameters
        """
        if preference_type == 'Homophilic':
            return create_homophilic_graph(G, preference_factor)
        elif preference_type == 'Heterophilic':
            return create_heterophilic_graph(G, preference_factor)
        elif preference_type == 'Neutral':
            return G, {'preference_type': 'Neutral', 'factor': 0}
        else:
            raise ValueError(f"Unsupported preference type: {preference_type}")
    
    @staticmethod
    def get_available_strategies():
        """Get all available strategy names
        
        Returns:
        List of strategy names
        """
        return list(STRATEGIES.keys())
    
    @staticmethod
    def get_algorithm_for_strategy(strategy_name):
        """Get algorithm type corresponding to specified strategy
        
        Parameters:
        strategy_name: Strategy name
        
        Returns:
        Algorithm type
        """
        if strategy_name not in ALGORITHM_MAP:
            raise ValueError(f"Unknown strategy name: {strategy_name}")
        return ALGORITHM_MAP[strategy_name]
