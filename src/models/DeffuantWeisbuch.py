import numpy as np

class DeffuantWeisbuchModel:
    '''Deffuant-Weisbuch (DW) opinion dynamics model'''
    
    def __init__(self, G, epsilon, mu=0.5, initial_opinions=None, max_iter=1000, record_every=1, random_state=None):
        '''
        Initialize DW model parameters
        
        Parameters:
            G: networkx graph object representing social network (undirected)
            epsilon: opinion difference threshold (0 < ε <= 1) (influence occurs only if |x_i - x_j| < epsilon)
            mu: opinion adjustment coefficient (0 < μ <= 0.5) (controls update magnitude)
            initial_opinions: initial opinion array (ordered by node list), shape (n,), range [0,1]; random if None
            max_iter: maximum number of iterations
            record_every: record history every N steps (>=1)
            random_state: random seed for reproducibility
        '''

        if epsilon <= 0 or epsilon > 1:
            raise ValueError("epsilon must be in (0, 1]")
        if mu <= 0 or mu > 0.5:
            raise ValueError("mu must be in (0, 0.5]")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        if record_every < 1:
            raise ValueError("record_every must be >= 1")

        self.G = G
        self.N = G.number_of_nodes() 
        self.is_directed = G.is_directed()
        self.epsilon = float(epsilon)
        self.mu = float(mu)
        self.max_iter = int(max_iter)
        self.record_every = int(record_every)

        self.nodes = list(G.nodes())
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}
        self.idx_to_node = {i: n for i, n in enumerate(self.nodes)}

        self.rng = np.random.default_rng(random_state)

        # Initialize opinions (range [0,1])
        if initial_opinions is None:
            self.opinions = self.rng.uniform(0, 1, self.N)
        else:
            arr = np.asarray(initial_opinions, dtype=float)
            if arr.shape != (self.N,):
                raise ValueError("initial_opinions must be shape (N,)")
            if not np.all((arr >= 0) & (arr <= 1)):
                raise ValueError("initial_opinions must be in [0,1]")
            self.opinions = arr.copy()
        
        self.opinions_history = [self.opinions.copy()]
        self.updates_count = 0

    def _sample_pair(self):
        # Randomly sample a node's internal index i, then sample j from its neighbors
        i = self.rng.integers(self.N)
        n_i = self.idx_to_node[i]
        if self.is_directed:
            neigh_nodes = set(self.G.predecessors(n_i)) | set(self.G.successors(n_i))
        else:
            neigh_nodes = set(self.G.neighbors(n_i))
        if not neigh_nodes:
            return None, None
        j_node = self.rng.choice(list(neigh_nodes))
        j = self.node_to_idx[j_node]
        return i, j

    def step(self, clip=True):
        '''Execute one update step, return whether a valid update occurred'''
        i, j = self._sample_pair()
        if i is None:
            return False  # no neighbors
        xi, xj = self.opinions[i], self.opinions[j]
        if abs(xi - xj) < self.epsilon:
            # Move opinions closer to each other
            new_xi = xi + self.mu * (xj - xi)
            new_xj = xj + self.mu * (xi - xj)
            if clip:
                new_xi = min(1.0, max(0.0, new_xi))
                new_xj = min(1.0, max(0.0, new_xj))
            self.opinions[i] = new_xi
            self.opinions[j] = new_xj
            self.updates_count += 1
            return True
        return False

    def simulate(self, early_stop_patience=10000):
        '''
        Run simulation
        
        Parameters:
            early_stop_patience: stop early if no updates occur for this many consecutive steps
        '''
        no_update_streak = 0
        for t in range(1, self.max_iter + 1):
            updated = self.step()
            no_update_streak = 0 if updated else (no_update_streak + 1)

            if t % self.record_every == 0:
                self.opinions_history.append(self.opinions.copy())

            if early_stop_patience is not None and no_update_streak >= early_stop_patience:
                break

        total_steps = len(self.opinions_history) - 1
        print(f"Simulation complete: recorded_steps={total_steps}, updates_count={self.updates_count}, "
            f"no_update_streak={no_update_streak}")

