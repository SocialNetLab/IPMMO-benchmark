import numpy as np
from scipy.integrate import solve_ivp

class SIModel:
    '''SI epidemic model'''
    
    def __init__(self, beta, N, I0, t_end, t_steps=1000):
        '''
        Initialize SI model parameters
        
        Parameters:
            beta: Contact infection rate (1/day), dI/dt = beta * S * I / N
            N: Total population (constant)
            I0: Initial number of infected individuals (0 <= I0 <= N)
            t_end: Simulation end time (days), > 0
            t_steps: Number of sampling steps (>=2)
        '''
        if N <= 0:
            raise ValueError("N must be positive")
        if not (0 <= I0 <= N):
            raise ValueError("I0 must be in [0, N]")
        if beta < 0:
            raise ValueError("beta cannot be negative")
        if t_end <= 0:
            raise ValueError("t_end must be positive")
        if t_steps < 2:
            raise ValueError("t_steps must be at least 2")

        self.beta = float(beta)
        self.N = float(N)
        self.I0 = float(I0)
        self.S0 = N - I0
        self.t_span = (0, t_end)
        self.t_eval = np.linspace(0, t_end, t_steps)
        
        self.results = None
    
    def _derivatives(self, t, y):
        '''Define differential equations'''
        S, I = y
        
        dS_dt = -self.beta * S * I / self.N
        dI_dt = self.beta * S * I / self.N
        
        return [dS_dt, dI_dt]

    def _analytic(self, t):
        # Analytic solution
        if self.I0 == 0:
            I = np.zeros_like(t)
            S = np.full_like(t, self.N)
            return S, I
        if self.I0 == self.N:
            I = np.full_like(t, self.N)
            S = np.zeros_like(t)
            return S, I
        ratio = (self.N - self.I0) / self.I0
        I = self.N / (1.0 + ratio * np.exp(-self.beta * t))
        S = self.N - I
        return S, I

    def simulate(self, return_analytic=True):
        '''Run simulation and return results dictionary.'''
        if self.I0 == 0 or self.I0 == self.N:
            S, I = self._analytic(self.t_eval)
            self.results = {'t': self.t_eval, 'S': S, 'I': I}
            if return_analytic:
                self.results['S_analytic'], self.results['I_analytic'] = S, I
            return self.results

        y0 = [self.S0, self.I0]
        sol = solve_ivp(self._derivatives, self.t_span, y0, t_eval=self.t_eval, rtol=1e-8, atol=1e-10)

        if not sol.success:
            raise RuntimeError(f"ODE solving failed: {sol.message}")

        S = sol.y[0].copy()
        I = sol.y[1].copy()

        total = S + I
        S *= (self.N / total)
        I *= (self.N / total)
        S = np.clip(S, 0.0, self.N)
        I = np.clip(I, 0.0, self.N)

        self.results = {'t': sol.t, 'S': S, 'I': I}

        if return_analytic:
            Sa, Ia = self._analytic(sol.t)
            self.results['S_analytic'] = Sa
            self.results['I_analytic'] = Ia

        return self.results

