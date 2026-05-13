import os
import sys
import numpy as np
import pygame
from pygame.locals import QUIT, K_r, K_v, K_h, K_f, K_n
from brain import VectoredBrain
from evolution import MUTATION_SIGMA
from grid_manager import (
    GridManager, WINDOW_W, WINDOW_H, N_AGENTS, GEN_FRAMES,
    SAVE_PATH_A, SAVE_PATH_B, STATE_PATH,
)

TARGET_FPS:  int   = 60
PHYSICS_DT:  float = 1.0 / 60.0
FAST_STEPS:  int   = 8     # physics iterations por frame em fast mode


def _try_load(
    gm: GridManager,
    brain_a: VectoredBrain,
    brain_b: VectoredBrain,
    rng: np.random.Generator,
) -> None:
    """Carrega estado e genomas salvos, se existirem. Falha silenciosa por arquivo."""

    # ── Estado da simulação ───────────────────────────────────────────
    if os.path.exists(STATE_PATH):
        data = np.load(STATE_PATH)
        gm.generation          = int(data["generation"])
        gm.best_fitness_ever_a = float(data["best_fitness_ever_a"])
        gm.best_fitness_ever_b = float(data["best_fitness_ever_b"])
        gm._fitness_history    = list(data["fitness_history"].astype(float))
        print(f"[load] estado: gen={gm.generation}  recA={gm.best_fitness_ever_a:.0f}  recB={gm.best_fitness_ever_b:.0f}")

    # ── Genomas ───────────────────────────────────────────────────────
    for path, brain, label in (
        (SAVE_PATH_A, brain_a, "brain_a"),
        (SAVE_PATH_B, brain_b, "brain_b"),
    ):
        if not os.path.exists(path):
            continue
        best = np.load(path)                              # shape (genome_size,)
        genomes = np.tile(best, (brain.n_agents, 1))      # (n_agents, genome_size)
        genomes += rng.normal(0.0, MUTATION_SIGMA, genomes.shape)
        brain.set_genome(genomes)
        print(f"[load] {label} carregado de '{path}'")


def _full_reset(
    gm: GridManager,
    brain_a: VectoredBrain,
    brain_b: VectoredBrain,
) -> None:
    """Reinicia a simulação do zero: gen 1, TUTORIAL, cérebros aleatórios."""
    gm.generation          = 1
    gm.gen_frame           = 0
    gm.best_fitness_ever_a = 0.0
    gm.best_fitness_ever_b = 0.0
    gm._fitness_history    = []
    gm.reset_all()
    gm.reset_fitness()
    fresh_a = VectoredBrain(n_agents=N_AGENTS)
    fresh_b = VectoredBrain(n_agents=N_AGENTS)
    brain_a.set_genome(fresh_a.get_genome())
    brain_b.set_genome(fresh_b.get_genome())
    print("[N] Nova simulação — voltando ao TUTORIAL gen 1")


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption(
        "Futebol de Botão — 1v1 Evolution  |  R: reset  N: nova simulação  V: telemetria  H: HUD  F: fast"
    )
    clock = pygame.time.Clock()

    gm      = GridManager()
    brain_a = VectoredBrain(n_agents=N_AGENTS)   # atacantes (azul)
    brain_b = VectoredBrain(n_agents=N_AGENTS)   # defensores (vermelho)

    _try_load(gm, brain_a, brain_b, gm._rng)

    show_telemetry: bool = False
    show_hud:       bool = True
    fast_mode:      bool = False

    running = True
    while running:
        # ── Event queue ────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == K_v:
                    show_telemetry = not show_telemetry
                elif event.key == K_h:
                    show_hud = not show_hud
                elif event.key == K_f:
                    fast_mode = not fast_mode
                elif event.key == K_r:
                    gm.reset_all()
                    gm.reset_fitness()
                    gm.gen_frame = 0
                elif event.key == K_n:
                    _full_reset(gm, brain_a, brain_b)

        # ── Physics + brain (repetido N vezes em fast mode) ────────────
        steps = FAST_STEPS if fast_mode else 1
        for _ in range(steps):
            obs_a, obs_b = gm.get_observations()
            actions_a = brain_a.forward(obs_a)
            if gm._is_duel:
                actions_b = brain_b.forward(obs_b)
            else:
                actions_b = None   # B inativo em TUTORIAL, CAÇADOR e CONE
            gm.apply_brain_actions(actions_a, PHYSICS_DT, actions_b)
            gm.step_all(PHYSICS_DT)
            gm._accumulate_fitness()
            gm.gen_frame += 1
            if gm.gen_frame >= GEN_FRAMES:
                gm.run_evolution(brain_a, brain_b)
                break   # uma evolução por frame, mesmo em fast mode

        # ── Render ─────────────────────────────────────────────────────
        gm.draw_all(screen)
        if show_telemetry:
            gm.draw_telemetry(screen)
        if show_hud:
            gm.draw_hud(screen)
        if fast_mode:
            _draw_fast_badge(screen, gm._hud_font)

        pygame.display.flip()
        clock.tick(TARGET_FPS)

    pygame.quit()
    sys.exit()


def _draw_fast_badge(surface: pygame.Surface, font: pygame.font.Font) -> None:
    label = font.render(f"  FAST ×{FAST_STEPS}  ", True, (10, 10, 10), (0, 220, 100))
    surface.blit(label, (surface.get_width() - label.get_width() - 8, 4))


if __name__ == "__main__":
    main()
