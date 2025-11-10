import numpy as np
from scipy.integrate import solve_ivp

class SIRModel:
    '''SIR (Susceptible–Infected–Recovered) model'''
    
    def __init__(self, beta, gamma, N, I0, R0=0, t_end=100, t_steps=1000):
        '''
        Initialize SIR model parameters
        
        Parameters:
            beta: Contact infection rate (1/day), dI/dt = beta * S * I / N - gamma * I
            gamma: Recovery rate (1/day) (fraction of infected recovering daily, 1/gamma is average infectious period)
            N: Total population (constant, S+I+R=N)
            I0: Initial number of infected individuals
            R0: Initial number of recovered individuals (default 0)
            t_end: Simulation duration (days)
            t_steps: Number of sampling steps
        '''
        if N <= 0:
            raise ValueError("N must be positive")
        if beta < 0 or gamma < 0:
            raise ValueError("beta, gamma cannot be negative")
        if I0 < 0 or R0 < 0 or I0 + R0 > N:
            raise ValueError("I0 >= 0, R0 >= 0 and I0 + R0 <= N required")
        if t_end <= 0:
            raise ValueError("t_end must be positive")
        if t_steps < 2:
            raise ValueError("t_steps must be at least 2")

        self.beta = float(beta)
        self.gamma = float(gamma)
        self.N = float(N)
        self.I0 = float(I0)
        self.R0 = float(R0)
        self.S0 = self.N - self.I0 - self.R0
        self.t_span = (0.0, float(t_end))
        self.t_eval = np.linspace(self.t_span[0], self.t_span[1], int(t_steps))
        
        self.results = None
    
    def _derivatives(self, t, y):
        '''Define differential equations for the SIR model'''
        S, I, R = y
        
        dS_dt = -self.beta * S * I / self.N
        dI_dt = self.beta * S * I / self.N - self.gamma * I
        dR_dt = self.gamma * I
        
        return [dS_dt, dI_dt, dR_dt]

    def simulate(self):
        '''Solve SIR equations and return results dictionary.'''
        if self.I0 == 0.0 and self.beta >= 0:
            t = self.t_eval
            S = np.full_like(t, self.S0, dtype=float)
            I = np.zeros_like(t, dtype=float)
            R = np.full_like(t, self.R0, dtype=float)
            R0_basic = (self.beta / self.gamma) if self.gamma > 0 else np.inf
            self.results = {'t': t, 'S': S, 'I': I, 'R': R, 'R0_basic': R0_basic}
            return self.results

        y0 = [self.S0, self.I0, self.R0]
        # RK45 Runge-Kutta method
        sol = solve_ivp(self._derivatives, self.t_span, y0, t_eval=self.t_eval,
                        method='RK45', rtol=1e-8, atol=1e-10)
        if not sol.success:
            raise RuntimeError(f"ODE solving failed: {sol.message}")

        S, I, R = sol.y[0].copy(), sol.y[1].copy(), sol.y[2].copy()

        total = S + I + R
        S *= (self.N / total)
        I *= (self.N / total)
        R *= (self.N / total)
        S = np.clip(S, 0.0, self.N)
        I = np.clip(I, 0.0, self.N)
        R = np.clip(R, 0.0, self.N)

        R0_basic = (self.beta / self.gamma) if self.gamma > 0 else np.inf

        S_star = self.N * self.gamma / self.beta if self.beta > 0 else np.inf
        idx_peak = None
        if np.isfinite(S_star):
            idx_peak = int(np.argmin(np.abs(S - S_star)))
        idx_peak_by_I = int(np.argmax(I))

        self.results = {
            't': sol.t,
            'S': S,
            'I': I,
            'R': R,
            'R0_basic': R0_basic,
            'peak': {
                'idx_by_Sstar': idx_peak,
                't_by_Sstar': sol.t[idx_peak] if idx_peak is not None else None,
                'I_by_Sstar': I[idx_peak] if idx_peak is not None else None,
                'idx_by_Imax': idx_peak_by_I,
                't_by_Imax': sol.t[idx_peak_by_I],
                'I_max': I[idx_peak_by_I]
            }
        }
        return self.results

