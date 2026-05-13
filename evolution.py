import numpy as np

N_ELITES: int = 6
MUTATION_SIGMA: float = 0.05


def evolve(
    genomes: np.ndarray,
    fitness: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Retorna (new_genomes, best_genome, best_idx).
    best_genome shape (genome_size,) — genoma pré-evolução do melhor agente.
    """
    n_agents, genome_size = genomes.shape
    ranked      = np.argsort(-fitness)
    best_idx    = int(ranked[0])
    best_genome = genomes[best_idx].copy()

    new_genomes = np.empty_like(genomes)

    for i, src in enumerate(ranked[:N_ELITES]):
        new_genomes[i] = genomes[src]

    n_children = n_agents - N_ELITES
    p1   = rng.integers(0, N_ELITES, size=n_children)
    p2   = rng.integers(0, N_ELITES, size=n_children)
    mask = rng.random((n_children, genome_size)) < 0.5
    children  = np.where(mask, new_genomes[p1], new_genomes[p2])
    children += rng.normal(0.0, MUTATION_SIGMA, children.shape)
    new_genomes[N_ELITES:] = children

    return new_genomes, best_genome, best_idx
