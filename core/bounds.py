"""
Defines the boundary handling strategy for the PSO.
The ClampBounds class clips particle positions to the allowed search space
and zeroes out velocity in corrected dimensions.

@Author: Luis Sanchez
@Date: March 2026
Parallel Programming
"""

import numpy as np

class ClampBounds:
    """
    Clamp boundary policy.
    Any particle that goes outside is moved back to the
    nearest boundary. Velocity is set to zero in corrected dimensions to
    prevent the particle from leaving the space again.
    This strategy was chosen for its simplicity and stability.
    """

    def apply(
        self,
        x: np.ndarray,
        v: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:

        new_x = np.clip(x, lower, upper)

        #new velocity = 0
        mask = new_x != x
        if np.any(mask):
            v = v.copy()
            v[mask] = 0.0

        return new_x, v