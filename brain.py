import numpy as np

# Network architecture constants
N_INPUTS:  int = 17   # 13 base inputs + 4 opponent inputs (dist, sin_angle, vx, vy)
N_HIDDEN:  int = 16
N_OUTPUTS: int = 6    # per motor: [angle, nudge, trigger] × 2 (linear + angular)


class VectoredBrain:
    """
    Manages the neural network weights for the entire population at once.

    Each agent has its own weight matrices. All 64 forward passes are
    executed as a single batch of matrix multiplications — no Python loop.

    Weight layout (per agent):
        obs (N_IN,) @ W1 (N_IN, N_HID) + b1 (N_HID,) → tanh → hidden (N_HID,)
        hidden      @ W2 (N_HID, N_OUT) + b2 (N_OUT,) → tanh → action (N_OUT,)

    Batch shape: (n_agents, ...) so einsum 'bi,bij->bj' handles all agents
    in one call — equivalent to n_agents independent matmuls, done by BLAS.
    """

    def __init__(
        self,
        n_agents: int,
        n_inputs: int = N_INPUTS,
        n_hidden: int = N_HIDDEN,
        n_outputs: int = N_OUTPUTS,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rng is None:
            rng = np.random.default_rng()

        self.n_agents  = n_agents
        self.n_inputs  = n_inputs
        self.n_hidden  = n_hidden
        self.n_outputs = n_outputs

        # Xavier / Glorot initialisation — keeps activations in a sensible range
        s1 = np.sqrt(2.0 / (n_inputs + n_hidden))
        s2 = np.sqrt(2.0 / (n_hidden + n_outputs))

        self.W1: np.ndarray = rng.standard_normal((n_agents, n_inputs,  n_hidden))  * s1
        self.b1: np.ndarray = np.zeros((n_agents, n_hidden))
        self.W2: np.ndarray = rng.standard_normal((n_agents, n_hidden, n_outputs)) * s2
        self.b2: np.ndarray = np.zeros((n_agents, n_outputs))

    # ------------------------------------------------------------------
    # Forward pass — fully vectorized, no agent-level Python loop
    # ------------------------------------------------------------------

    def forward(self, obs: np.ndarray) -> np.ndarray:
        """
        obs     : (n_agents, n_inputs)   — normalized observations
        returns : (n_agents, n_outputs)  — actions in (-1, 1)
        """
        # einsum 'bi,bij->bj':  for each agent b, dot obs[b] with W1[b]
        hidden = np.tanh(np.einsum("bi,bij->bj", obs, self.W1) + self.b1)
        return  np.tanh(np.einsum("bi,bij->bj", hidden, self.W2) + self.b2)

    # ------------------------------------------------------------------
    # Evolution helpers (placeholders for Phase 3)
    # ------------------------------------------------------------------

    def get_genome(self) -> np.ndarray:
        """Flatten all weights into a 1-D array per agent → (n_agents, genome_size)."""
        parts = [self.W1.reshape(self.n_agents, -1),
                 self.b1,
                 self.W2.reshape(self.n_agents, -1),
                 self.b2]
        return np.concatenate(parts, axis=1)

    def set_genome(self, genome: np.ndarray) -> None:
        """Restore weights from a (n_agents, genome_size) array."""
        na = self.n_agents
        ni, nh, no = self.n_inputs, self.n_hidden, self.n_outputs
        cuts = np.cumsum([ni * nh, nh, nh * no])
        w1_flat, b1_flat, w2_flat, b2_flat = np.split(genome, cuts, axis=1)
        self.W1 = w1_flat.reshape(na, ni, nh)
        self.b1 = b1_flat
        self.W2 = w2_flat.reshape(na, nh, no)
        self.b2 = b2_flat
