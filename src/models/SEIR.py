import numpy as np
from scipy.integrate import solve_ivp

class SEIRModel:
    """SEIR epidemic model"""
    
    def __init__(self, beta, sigma, gamma, N, E0, I0, R0=0, t_end=150, t_steps=1500):
        """
        Initialize SEIR model parameters
        
        Parameters:
            beta: Contact infection rate (1/day), dS/dt = -beta * S * I / N
            sigma: Rate of exposed to infectious (1/day), average incubation period 1/sigma
            gamma: Recovery rate (1/day), average infectious period 1/gamma
            N: Total population (constant, S+E+I+R=N)
            E0: Initial number of exposed individuals (latent infected)
            I0: Initial number of infectious individuals (contagious)
            R0: Initial number of recovered individuals (default 0)
            t_end: Simulation duration (days)
            t_steps: Number of sampling steps
        """
        if N <= 0:
            raise ValueError("N must be positive")
        if beta < 0 or sigma < 0 or gamma < 0:
            raise ValueError("beta, sigma, gamma cannot be negative")
        if E0 < 0 or I0 < 0 or R0 < 0 or (E0 + I0 + R0 > N):
            raise ValueError("E0 >= 0, I0 >= 0, R0 >= 0 and E0 + I0 + R0 <= N required")
        if t_end <= 0:
            raise ValueError("t_end must be positive")
        if t_steps < 2:
            raise ValueError("t_steps must be at least 2")

        self.beta = float(beta)
        self.sigma = float(sigma)
        self.gamma = float(gamma)
        self.N = float(N)
        self.E0 = float(E0)
        self.I0 = float(I0)
        self.R0_init = float(R0)

        self.S0 = self.N - self.E0 - self.I0 - self.R0_init
        self.t_span = (0.0, float(t_end))
        self.t_eval = np.linspace(self.t_span[0], self.t_span[1], int(t_steps))
        
        self.results = None
        self.R0_basic = (self.beta / self.gamma) if self.gamma > 0 else np.inf

    def _derivatives(self, t, y):
        """Define differential equations for the SEIR model"""
        S, E, I, R = y

        dS_dt = -self.beta * S * I / self.N
        dE_dt = self.beta * S * I / self.N - self.sigma * E
        dI_dt = self.sigma * E - self.gamma * I
        dR_dt = self.gamma * I

        return [dS_dt, dE_dt, dI_dt, dR_dt]

    def simulate(self):
        """Solve SEIR equations and return results dictionary."""
        if self.I0 == 0.0 and self.E0 == 0.0:
            t = self.t_eval
            S = np.full_like(t, self.S0, dtype=float)
            E = np.zeros_like(t, dtype=float)
            I = np.zeros_like(t, dtype=float)
            R = np.full_like(t, self.R0_init, dtype=float)
            self.results = {'t': t, 'S': S, 'E': E, 'I': I, 'R': R, 'R0_basic': self.R0_basic}
            return self.results

        y0 = [self.S0, self.E0, self.I0, self.R0_init]
        sol = solve_ivp(self._derivatives, self.t_span, y0, t_eval=self.t_eval,
                        method='RK45', rtol=1e-8, atol=1e-10)
        if not sol.success:
            raise RuntimeError(f"ODE solving failed: {sol.message}")

        S, E, I, R = sol.y
        total = S + E + I + R
        S *= (self.N / total)
        E *= (self.N / total)
        I *= (self.N / total)
        R *= (self.N / total)
        S = np.clip(S, 0.0, self.N)
        E = np.clip(E, 0.0, self.N)
        I = np.clip(I, 0.0, self.N)
        R = np.clip(R, 0.0, self.N)

        idx_peak = int(np.argmax(I))
        peak_info = {
            'idx': idx_peak,
            't': sol.t[idx_peak],
            'I_max': I[idx_peak],
            'S_at_peak': S[idx_peak],
            'E_at_peak': E[idx_peak],
            'R_at_peak': R[idx_peak]
        }

        self.results = {
            't': sol.t, 'S': S, 'E': E, 'I': I, 'R': R,
            'R0_basic': self.R0_basic, 'peak': peak_info
        }
        return self.results

