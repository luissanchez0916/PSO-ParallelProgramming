"""
Stores the swarm state: positions, velocities and personal/global bests.

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np


class Swarm:
    """
    Holds the full state of the PSO swarm at any point during the run.
    Using NumPy arrays allows operating on all particles at once,
    which is more efficient than looping over individual Particle objects.
    """

    def __init__(
        self,
        x: np.ndarray,       #positions 
        v: np.ndarray,       #velocities    
        pbest_x: np.ndarray, #best personal position of particle
        pbest_f: np.ndarray, #best personal fitness of particle
        gbest_x: np.ndarray, #best global position
        gbest_f: float,      #best global fitness
        n_particles: int,
        dim: int,
    ) -> None:
        self.x = x
        self.v = v
        self.pbest_x = pbest_x
        self.pbest_f = pbest_f
        self.gbest_x = gbest_x
        self.gbest_f = float(gbest_f)
        self.n_particles = int(n_particles)
        self.dim = int(dim)