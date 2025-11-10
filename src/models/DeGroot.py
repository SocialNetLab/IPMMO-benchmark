import numpy as np

class DeGrootModel:
    """DeGroot opinion dynamics model"""
    
    def __init__(self, G, initial_opinions=None, max_iter=100, tol=1e-6, alpha_self=None, use_in_neighbors_for_digraph=True, random_state=None):
        """
        Initialize DeGroot model parameters
        
        Parameters:
            G: networkx graph object representing social network
            initial_opinions: initial opinion array, shape (n,); random from U[-1,1] if None
            max_iter: maximum number of iterations
            tol: convergence threshold (||x_{t+1}-x_t||_2)
            alpha_self: self-weight (0<=alpha_self<1). If None, weights are equally distributed
            use_in_neighbors_for_digraph: use predecessors for DiGraph information sources
            random_state: random seed for reproducibility
        """

        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        if tol <= 0:
            raise ValueError("tol must be > 0")
        if alpha_self is not None and not (0 <= alpha_self < 1):
            raise ValueError("alpha_self must be in [0,1)")

        self.G = G
        self.N = G.number_of_nodes()
        self.is_directed = G.is_directed()
        self.max_iter = max_iter
        self.tol = tol
        self.alpha_self = alpha_self
        self.use_in_neighbors_for_digraph = use_in_neighbors_for_digraph

        self.nodes = list(G.nodes())
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}
        self.idx_to_node = {i: n for i, n in enumerate(self.nodes)}

        self.rng = np.random.default_rng(random_state)

        # Initialize opinions (range [-1, 1] to represent opposing views)
        if initial_opinions is None:
            self.initial_opinions = self.rng.uniform(-1, 1, self.N)
        else:
            arr = np.asarray(initial_opinions, dtype=float)
            if arr.shape != (self.N,):
                raise ValueError("initial_opinions must be shape (N,)")
            self.initial_opinions = arr.copy()
        
        # Build trust matrix
        self.trust_matrix = self._build_trust_matrix()
        
        self.opinions_history = []
        self.converged = False

    def _neighbors(self, node):
        if self.is_directed and self.use_in_neighbors_for_digraph:
            # In-neighbors
            return list(self.G.predecessors(node))
        else:
            # Undirected graph
            return list(self.G.neighbors(node))

    def _build_trust_matrix(self):
        """Build row-stochastic W. Supports self-weight alpha_self and edge weight normalization."""
        W = np.zeros((self.N, self.N), dtype=float)
        for i_idx, i_node in enumerate(self.nodes):
            neigh = self._neighbors(i_node)

            weights = []
            total_w = 0.0
            if self.alpha_self is None:
                for j_node in neigh:
                    if self.G.has_edge(j_node, i_node):
                        d = self.G[j_node][i_node]
                    elif self.G.has_edge(i_node, j_node):
                        d = self.G[i_node][j_node]
                    else:
                        d = {}
                    w = d.get('weight', 1.0)
                    weights.append((j_node, w))
                    total_w += w
                # Self weight: set to 1 (same level as neighbor weights)
                self_weight = 1.0
                total = total_w + self_weight
                # Allocate weights
                for j_node, w in weights:
                    j_idx = self.node_to_idx[j_node]
                    W[i_idx, j_idx] = w / total
                W[i_idx, i_idx] = self_weight / total
            else:
                # Specified self-weight alpha_self
                W[i_idx, i_idx] = self.alpha_self
                remain = 1.0 - self.alpha_self
                if len(neigh) == 0:
                    # No neighbors
                    W[i_idx, i_idx] = 1.0
                else:
                    for j_node in neigh:
                        if self.G.has_edge(j_node, i_node):
                            d = self.G[j_node][i_node]
                        elif self.G.has_edge(i_node, j_node):
                            d = self.G[i_node][j_node]
                        else:
                            d = {}
                        w = d.get('weight', 1.0)
                        weights.append((j_node, w))
                        total_w += w
                    if total_w == 0:
                        for j_node in neigh:
                            j_idx = self.node_to_idx[j_node]
                            W[i_idx, j_idx] = remain / len(neigh)
                    else:
                        for j_node, w in weights:
                            j_idx = self.node_to_idx[j_node]
                            W[i_idx, j_idx] = remain * (w / total_w)

            # normalize row sum
            row_sum = W[i_idx].sum()
            if row_sum == 0:
                W[i_idx, i_idx] = 1.0
            else:
                W[i_idx] /= row_sum
        return W
    
    def simulate(self):
        """Run opinion evolution simulation"""
        x = self.initial_opinions.copy()
        self.opinions_history = [x.copy()]
        for t in range(self.max_iter):
            x_next = self.trust_matrix @ x
            diff = np.linalg.norm(x_next - x, ord=2)
            self.opinions_history.append(x_next.copy())
            if diff < self.tol:
                self.converged = True
                print(f"Model converged at step {t+1}, ||Δ||={diff:.3e}")
                break
            x = x_next
        if not self.converged:
            print(f"Reached maximum iterations ({self.max_iter}), did not meet tol={self.tol}")

