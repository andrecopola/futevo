import math
import numpy as np
import pygame
from agent import Agent
from ball import Ball
from brain import N_INPUTS
from simulation_field import SimulationField
from evolution import evolve, N_ELITES

# Window / grid layout — 8×8 grid, Full HD com gaps e margens
WINDOW_W: int = 1920
WINDOW_H: int = 1080
GRID_COLS: int = 8
GRID_ROWS: int = 8

GAP:        int = 8    # pixels de separação entre células
MARGIN_X:   int = 12   # margem esquerda / direita
MARGIN_TOP: int = 36   # margem superior (abaixo do HUD)
MARGIN_BOT: int = 12   # margem inferior

# CELL_W = (1920 - 2×12 - 7×8) // 8 = 1840 // 8 = 230
# CELL_H = (1080 -  36 -  12 - 7×8) // 8 = 976 // 8 = 122
CELL_W: int = (WINDOW_W - 2 * MARGIN_X - (GRID_COLS - 1) * GAP) // GRID_COLS
CELL_H: int = (WINDOW_H - MARGIN_TOP - MARGIN_BOT - (GRID_ROWS - 1) * GAP) // GRID_ROWS

# Internal field dimensions (mirrors SimulationField constants)
FIELD_W: int = SimulationField.WIDTH   # 1600
FIELD_H: int = SimulationField.HEIGHT  # 1000

# Currículo de 4 estágios
TUTORIAL_END: int = 20    # gen 1–20:   spawn fixo, B ausente
HUNTER_END:   int = 40    # gen 21–40:  spawn aleatório, B ausente
CONE_END:     int = 60    # gen 41–60:  B presente mas dormante (obstáculo)
# DUELO: gen 61+, competição total + transfer learning

# Colour palette
_C_BG             = (10,  10,  10)    # fundo de cada célula
_C_GAP            = (22,  22,  30)    # separador entre células
_C_AGENT_A        = (30,  100, 255)   # azul — atacante
_C_AGENT_B        = (255,  60,  60)   # vermelho — defensor
_C_AGENT_B_DORMANT = (70,  25,  25)   # vermelho escuro — defensor dormindo no warm-up
_C_BALL           = (255, 255, 255)   # branco
_C_FOCUS          = (255,   0, 255)   # magenta neon — líder geral

_BALL_PX_RADIUS: int = max(2, round(Ball.RADIUS * CELL_W / FIELD_W))

# ── Brain / observation constants ─────────────────────────────────────
N_AGENTS: int = GRID_COLS * GRID_ROWS          # 64

# Goals: atacante ataca trave direita; defensor ataca trave esquerda
_GOAL_RIGHT_POS = np.array([1550.0, 500.0])
_GOAL_LEFT_POS  = np.array([  50.0, 500.0])
_FIELD_DIAG: float = math.sqrt(FIELD_W ** 2 + FIELD_H ** 2)  # ~1887 u

_MAX_LINEAR_SPEED: float = 300.0
_MAX_ANGULAR_VEL:  float = Agent.MAX_ANGULAR_VELOCITY
_MAX_SPIN:         float = 5.0

BRAIN_FORCE_MAG:  float = 50_000.0
BRAIN_TORQUE_MAG: float = 80_000.0

# Telemetry overlay colours
_C_TEL_AB  = (0,  140, 180)
_C_TEL_BG  = (220, 140,  0)
_C_GOAL    = (255, 200,  0)

# ── Evolução / Fitness ─────────────────────────────────────────────────
GEN_FRAMES:          int   = 900
GOAL_RIGHT_X_MIN:    float = 1550.0
GOAL_LEFT_X_MAX:     float =   50.0
GOAL_Y_MID:          float = 500.0
GOAL_Y_TOL:          float = 150.0
GOAL_BONUS:          float = 10_000.0
DEFENSE_BONUS:       float =  5_000.0   # bônus por sobreviver a geração sem tomar gol
ENERGY_PEN:          float = 0.001
COLLISION_PEN:       float = 2.0        # penalidade por briga sem bola
BALL_CONTEST_RADIUS: float = 250.0      # raio dentro do qual a bola "justifica" contato
IMPACT_BONUS_COEFF:  float = 0.3
STUCK_CHECK_FRAMES:  int   = 300
STUCK_RADIUS:        float = 10.0
SAVE_PATH_A:         str   = "best_genome_a.npy"
SAVE_PATH_B:         str   = "best_genome_b.npy"
STATE_PATH:          str   = "sim_state.npz"

# ── HUD ────────────────────────────────────────────────────────────────
_HUD_H        = 24
_HUD_ALPHA    = 180
_C_HUD_BG     = (10,  10,  30)
_C_HUD_TEXT   = (220, 220, 220)
_C_TIMER_BAR  = (0,  200,  80)
_C_TIMER_MPTY = (40,  40,  40)


def _field_to_screen(px: float, py: float, row: int, col: int) -> tuple[int, int]:
    """Map internal field coordinates to pygame pixel coords inside a grid cell."""
    sx = px / FIELD_W * CELL_W
    sy = (1.0 - py / FIELD_H) * CELL_H   # Y-flip (pymunk Y-up → pygame Y-down)
    return (
        int(MARGIN_X   + col * (CELL_W + GAP) + sx),
        int(MARGIN_TOP + row * (CELL_H + GAP) + sy),
    )


class GridManager:
    def __init__(self) -> None:
        self._rng: np.random.Generator = np.random.default_rng()
        # generation deve ser definido antes de _field_reset (usado nas properties)
        self.generation: int = 1

        self.fields: list[list[SimulationField]] = [
            [SimulationField(r, c) for c in range(GRID_COLS)]
            for r in range(GRID_ROWS)
        ]
        for row in self.fields:
            for field in row:
                self._field_reset(field)

        # ── Estado evolutivo — dois times independentes ───────────────
        self.fitness_a:           np.ndarray  = np.zeros(N_AGENTS, dtype=np.float64)
        self.fitness_b:           np.ndarray  = np.zeros(N_AGENTS, dtype=np.float64)
        self.gen_frame:           int         = 0
        self.leader_idx_a:        int         = 0
        self.leader_idx_b:        int         = 0
        self.best_fitness_ever_a: float       = 0.0
        self.best_fitness_ever_b: float       = 0.0
        self._fitness_history:    list[float] = []
        self._stuck_checked:      bool        = False

        pygame.font.init()
        self._hud_font: pygame.font.Font = pygame.font.SysFont("monospace", 18)

    # ── Properties de estágio ──────────────────────────────────────────

    @property
    def stage_name(self) -> str:
        g = self.generation
        if g <= TUTORIAL_END: return "TUTORIAL"
        if g <= HUNTER_END:   return "CACADOR"
        if g <= CONE_END:     return "CONE"
        return "DUELO"

    @property
    def _b_physical(self) -> bool:
        """B está fisicamente no campo (CONE e DUELO)."""
        return self.generation > HUNTER_END

    @property
    def _is_duel(self) -> bool:
        """Competição total ativa (DUELO)."""
        return self.generation > CONE_END

    def _field_reset(self, field: SimulationField) -> None:
        """Reset respeitando o estágio atual: spawn fixo no TUTORIAL, B ausente antes do CONE."""
        rng = None if self.generation <= TUTORIAL_END else self._rng
        field.reset(rng, include_b=self._b_physical)

    # ------------------------------------------------------------------
    # Physics
    # ------------------------------------------------------------------

    def step_all(self, dt: float) -> None:
        for row in self.fields:
            for field in row:
                field.step(dt)

    def reset_all(self) -> None:
        for row in self.fields:
            for field in row:
                self._field_reset(field)
                field.attacker_scored = False
                field.defender_scored = False
        self._stuck_checked = False

    def _accumulate_fitness(self) -> None:
        """Chamado APÓS step_all() — posições já liquidadas pela física."""
        best_a, best_b, best_i_a, best_i_b = -1.0, -1.0, 0, 0
        gx_r, gy_r = _GOAL_RIGHT_POS[0], _GOAL_RIGHT_POS[1]
        gx_l, gy_l = _GOAL_LEFT_POS[0],  _GOAL_LEFT_POS[1]
        b_physical = self._b_physical  # B existe fisicamente (CONE + DUELO)
        is_duel    = self._is_duel     # Competição total (DUELO)
        idx = 0
        for row in self.fields:
            for field in row:
                bp = field.ball.body.position
                bx, by = bp.x, bp.y

                dist_right = math.sqrt((bx - gx_r) ** 2 + (by - gy_r) ** 2)
                dist_left  = math.sqrt((bx - gx_l) ** 2 + (by - gy_l) ** 2)
                ball_vx = field.ball.body.velocity.x

                # ── Gol na trave direita (atacante marca) ──────────────
                attacker_goal_bonus = 0.0
                if bx >= GOAL_RIGHT_X_MIN and abs(by - GOAL_Y_MID) <= GOAL_Y_TOL:
                    if not field.attacker_scored:
                        attacker_goal_bonus = GOAL_BONUS
                        field.attacker_scored = True
                    self._field_reset(field)
                    bx = field.ball.body.position.x
                    by = field.ball.body.position.y
                    dist_right = math.sqrt((bx - gx_r) ** 2 + (by - gy_r) ** 2)
                    dist_left  = math.sqrt((bx - gx_l) ** 2 + (by - gy_l) ** 2)

                # ── Gol na trave esquerda — apenas no DUELO ────────────
                defender_goal_bonus = 0.0
                if is_duel and bx <= GOAL_LEFT_X_MAX and abs(by - GOAL_Y_MID) <= GOAL_Y_TOL:
                    if not field.defender_scored:
                        defender_goal_bonus = GOAL_BONUS
                        field.defender_scored = True
                    self._field_reset(field)
                    bx = field.ball.body.position.x
                    by = field.ball.body.position.y
                    dist_right = math.sqrt((bx - gx_r) ** 2 + (by - gy_r) ** 2)
                    dist_left  = math.sqrt((bx - gx_l) ** 2 + (by - gy_l) ** 2)

                # ── Penalidade colisão A↔B — quando B está no campo ────
                collision_pen_a = collision_pen_b = 0.0
                if b_physical and field.agents_colliding:
                    ax_  = field.agent.body.position.x
                    ay_  = field.agent.body.position.y
                    bax_ = field.agent_b.body.position.x
                    bay_ = field.agent_b.body.position.y
                    dist_ball_to_a = math.sqrt((bx - ax_)  ** 2 + (by - ay_)  ** 2)
                    dist_ball_to_b = math.sqrt((bx - bax_) ** 2 + (by - bay_) ** 2)
                    if min(dist_ball_to_a, dist_ball_to_b) > BALL_CONTEST_RADIUS:
                        collision_pen_a = COLLISION_PEN
                        collision_pen_b = COLLISION_PEN
                field.agents_colliding = False

                # ── Fitness atacante (sempre) ───────────────────────────
                dir_a    = 2.0 if ball_vx > 0 else 1.0
                energy_a = ENERGY_PEN * (field.agent.linear_charge + field.agent.angular_charge)
                impact_a = field.impact_bonus * IMPACT_BONUS_COEFF
                field.impact_bonus = 0.0

                self.fitness_a[idx] += (
                    dir_a / max(dist_right, 1.0)
                    + attacker_goal_bonus
                    + impact_a
                    - energy_a
                    - collision_pen_a
                )

                # ── Fitness defensor — apenas no DUELO ─────────────────
                impact_b = field.impact_bonus_b * IMPACT_BONUS_COEFF
                field.impact_bonus_b = 0.0
                if is_duel:
                    dir_b    = 2.0 if ball_vx < 0 else 1.0
                    energy_b = ENERGY_PEN * (field.agent_b.linear_charge + field.agent_b.angular_charge)
                    self.fitness_b[idx] += (
                        dir_b * dist_right / _FIELD_DIAG
                        + defender_goal_bonus
                        + impact_b
                        - energy_b
                        - collision_pen_b
                    )

                if self.fitness_a[idx] > best_a:
                    best_a, best_i_a = self.fitness_a[idx], idx
                if self.fitness_b[idx] > best_b:
                    best_b, best_i_b = self.fitness_b[idx], idx
                idx += 1

        self.leader_idx_a = best_i_a
        self.leader_idx_b = best_i_b

        # Anti-stuck: verifica uma vez por geração no frame 300
        if self.gen_frame == STUCK_CHECK_FRAMES and not self._stuck_checked:
            self._stuck_checked = True
            for row in self.fields:
                for field in row:
                    bp = field.ball.body.position
                    dx = bp.x - field.ball_spawn_x
                    dy = bp.y - field.ball_spawn_y
                    if math.sqrt(dx ** 2 + dy ** 2) < STUCK_RADIUS:
                        self._field_reset(field)

    def reset_fitness(self) -> None:
        self.fitness_a[:] = 0.0
        self.fitness_b[:] = 0.0
        self._stuck_checked = False

    def run_evolution(self, brain_a, brain_b) -> None:
        # Bônus de defesa apenas no DUELO
        if self._is_duel:
            idx = 0
            for row in self.fields:
                for field in row:
                    if not field.attacker_scored:
                        self.fitness_b[idx] += DEFENSE_BONUS
                    idx += 1

        # Evolui atacantes (sempre)
        genomes_a = brain_a.get_genome()
        new_a, best_a, best_idx_a = evolve(genomes_a, self.fitness_a, self._rng)
        if float(self.fitness_a[best_idx_a]) > self.best_fitness_ever_a:
            self.best_fitness_ever_a = float(self.fitness_a[best_idx_a])
            np.save(SAVE_PATH_A, best_a)
        brain_a.set_genome(new_a)

        # Evolui defensores apenas no DUELO
        if self._is_duel:
            genomes_b = brain_b.get_genome()
            new_b, best_b, best_idx_b = evolve(genomes_b, self.fitness_b, self._rng)
            if float(self.fitness_b[best_idx_b]) > self.best_fitness_ever_b:
                self.best_fitness_ever_b = float(self.fitness_b[best_idx_b])
                np.save(SAVE_PATH_B, best_b)
            brain_b.set_genome(new_b)

        gen_mean = float(np.mean(self.fitness_a))
        self._fitness_history.append(gen_mean)
        if len(self._fitness_history) > 5:
            self._fitness_history = self._fitness_history[-5:]

        self.generation += 1
        self.gen_frame = 0
        self.reset_fitness()
        self.reset_all()

        # ── Transfer Learning: ao entrar no DUELO, copia brain_a → brain_b ──
        if self.generation == CONE_END + 1:
            brain_b.set_genome(brain_a.get_genome().copy())
            print("[DUELO] Transfer Learning: Brain_A -> Brain_B  (defensor acorda com habilidade do atacante)")

        # Persiste estado a cada geração para retomada futura
        np.savez(
            STATE_PATH,
            generation=np.int64(self.generation),
            best_fitness_ever_a=np.float64(self.best_fitness_ever_a),
            best_fitness_ever_b=np.float64(self.best_fitness_ever_b),
            fitness_history=np.array(self._fitness_history, dtype=np.float64),
        )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def draw_all(self, surface: pygame.Surface) -> None:
        surface.fill(_C_GAP)
        show_b  = self._b_physical
        color_b = _C_AGENT_B if self._is_duel else _C_AGENT_B_DORMANT
        for row in self.fields:
            for field in row:
                r, c = field.row, field.col
                cell_x = MARGIN_X   + c * (CELL_W + GAP)
                cell_y = MARGIN_TOP + r * (CELL_H + GAP)
                pygame.draw.rect(surface, _C_BG, (cell_x, cell_y, CELL_W, CELL_H))
                self._draw_field(surface, field, color_b, show_b)
        self._draw_leader_borders(surface)

    def _draw_agent(
        self,
        surface: pygame.Surface,
        agent: "Agent",
        color: tuple,
        row: int,
        col: int,
    ) -> None:
        body = agent.body
        world_verts = [body.local_to_world(v) for v in agent.shape.get_vertices()]
        screen_verts = [_field_to_screen(wx, wy, row, col) for wx, wy in world_verts]
        if len(screen_verts) >= 3:
            pygame.draw.polygon(surface, color, screen_verts)

    def _draw_field(
        self,
        surface: pygame.Surface,
        field: SimulationField,
        color_b: tuple = _C_AGENT_B,
        show_b: bool = True,
    ) -> None:
        r, c = field.row, field.col

        # Atacante — sempre azul
        self._draw_agent(surface, field.agent, _C_AGENT_A, r, c)
        # Defensor — apenas quando fisicamente presente (CONE + DUELO)
        if show_b:
            self._draw_agent(surface, field.agent_b, color_b, r, c)

        # Bola
        bx, by = field.ball.body.position
        bsx, bsy = _field_to_screen(bx, by, r, c)
        pygame.draw.circle(surface, _C_BALL, (bsx, bsy), _BALL_PX_RADIUS)

        # Trave direita — sempre azul (gol do atacante)
        gp_top = _field_to_screen(FIELD_W, GOAL_Y_MID + GOAL_Y_TOL, r, c)
        gp_bot = _field_to_screen(FIELD_W, GOAL_Y_MID - GOAL_Y_TOL, r, c)
        gp_x   = MARGIN_X + (c + 1) * (CELL_W + GAP) - GAP - 1
        pygame.draw.line(surface, _C_AGENT_A, (gp_x, gp_top[1]), (gp_x, gp_bot[1]), 2)

        # Trave esquerda — apenas quando B está no campo
        if show_b:
            gl_top = _field_to_screen(0, GOAL_Y_MID + GOAL_Y_TOL, r, c)
            gl_bot = _field_to_screen(0, GOAL_Y_MID - GOAL_Y_TOL, r, c)
            gl_x   = MARGIN_X + c * (CELL_W + GAP)
            pygame.draw.line(surface, color_b, (gl_x, gl_top[1]), (gl_x, gl_bot[1]), 2)

    def _draw_leader_borders(self, surface: pygame.Surface) -> None:
        # Azul = melhor atacante, Vermelho = melhor defensor
        for idx, color in ((self.leader_idx_a, _C_AGENT_A), (self.leader_idx_b, _C_AGENT_B)):
            lr = idx // GRID_COLS
            lc = idx %  GRID_COLS
            fx = MARGIN_X   + lc * (CELL_W + GAP)
            fy = MARGIN_TOP + lr * (CELL_H + GAP)
            pygame.draw.rect(surface, color, (fx, fy, CELL_W, CELL_H), 2)

    # ------------------------------------------------------------------
    # Perception — observation matrices para os dois times
    # ------------------------------------------------------------------

    def get_observations(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (obs_a, obs_b), each (N_AGENTS, N_INPUTS=17).

        Inputs 0-12 (same structure as Phase 3):
          [0]    dist self→ball  / FIELD_DIAG
          [1,2]  sin, cos angle self→ball
          [3]    dist ball→own_goal / FIELD_DIAG   (right goal for A, left for B)
          [4,5]  sin, cos angle ball→own_goal
          [6]    self linear speed / _MAX_LINEAR_SPEED
          [7]    self angular velocity / _MAX_ANGULAR_VEL
          [8]    ball spin / _MAX_SPIN
          [9,10] sin, cos of self body angle
          [11]   self linear_charge
          [12]   self angular_charge
        Inputs 13-16 (new — opponent):
          [13]   dist self→opponent / FIELD_DIAG
          [14]   sin(angle self→opponent)
          [15]   opponent vx / _MAX_LINEAR_SPEED  (clamped)
          [16]   opponent vy / _MAX_LINEAR_SPEED  (clamped)
        """
        obs_a = np.empty((N_AGENTS, N_INPUTS), dtype=np.float32)
        obs_b = np.empty((N_AGENTS, N_INPUTS), dtype=np.float32)
        gx_r, gy_r = _GOAL_RIGHT_POS[0], _GOAL_RIGHT_POS[1]
        gx_l, gy_l = _GOAL_LEFT_POS[0],  _GOAL_LEFT_POS[1]
        idx = 0
        for row in self.fields:
            for field in row:
                ag_a = field.agent.body
                ag_b = field.agent_b.body
                bl   = field.ball.body

                ax, ay  = ag_a.position.x, ag_a.position.y
                bax, bay = ag_b.position.x, ag_b.position.y
                bx, by  = bl.position.x,   bl.position.y

                # Ball position shared
                dx_ab_a = bx - ax;  dy_ab_a = by - ay
                dx_ab_b = bx - bax; dy_ab_b = by - bay

                dist_ab_a = math.sqrt(dx_ab_a ** 2 + dy_ab_a ** 2)
                dist_ab_b = math.sqrt(dx_ab_b ** 2 + dy_ab_b ** 2)
                inv_ab_a = 1.0 / dist_ab_a if dist_ab_a > 1e-6 else 0.0
                inv_ab_b = 1.0 / dist_ab_b if dist_ab_b > 1e-6 else 0.0

                # Ball → own goal
                dx_bg_r = gx_r - bx; dy_bg_r = gy_r - by   # for attacker
                dx_bg_l = gx_l - bx; dy_bg_l = gy_l - by   # for defender
                dist_bg_r = math.sqrt(dx_bg_r ** 2 + dy_bg_r ** 2)
                dist_bg_l = math.sqrt(dx_bg_l ** 2 + dy_bg_l ** 2)
                inv_bg_r = 1.0 / dist_bg_r if dist_bg_r > 1e-6 else 0.0
                inv_bg_l = 1.0 / dist_bg_l if dist_bg_l > 1e-6 else 0.0

                # Self speeds
                vax, vay = ag_a.velocity.x, ag_a.velocity.y
                vbx, vby = ag_b.velocity.x, ag_b.velocity.y
                speed_a = math.sqrt(vax ** 2 + vay ** 2) / _MAX_LINEAR_SPEED
                speed_b = math.sqrt(vbx ** 2 + vby ** 2) / _MAX_LINEAR_SPEED

                angle_a = ag_a.angle
                angle_b = ag_b.angle
                spin = field.ball.spin

                # Opponent vectors
                dx_opp_a = bax - ax; dy_opp_a = bay - ay   # A sees B as opponent
                dx_opp_b = ax - bax; dy_opp_b = ay - bay   # B sees A as opponent
                dist_opp_a = math.sqrt(dx_opp_a ** 2 + dy_opp_a ** 2)
                dist_opp_b = math.sqrt(dx_opp_b ** 2 + dy_opp_b ** 2)
                inv_opp_a = 1.0 / dist_opp_a if dist_opp_a > 1e-6 else 0.0
                inv_opp_b = 1.0 / dist_opp_b if dist_opp_b > 1e-6 else 0.0

                # ── obs_a (atacante) ───────────────────────────────────
                obs_a[idx, 0]  = dist_ab_a / _FIELD_DIAG
                obs_a[idx, 1]  = dy_ab_a * inv_ab_a
                obs_a[idx, 2]  = dx_ab_a * inv_ab_a
                obs_a[idx, 3]  = dist_bg_r / _FIELD_DIAG
                obs_a[idx, 4]  = dy_bg_r * inv_bg_r
                obs_a[idx, 5]  = dx_bg_r * inv_bg_r
                obs_a[idx, 6]  = min(speed_a, 1.0)
                obs_a[idx, 7]  = max(-1.0, min(ag_a.angular_velocity / _MAX_ANGULAR_VEL, 1.0))
                obs_a[idx, 8]  = max(-1.0, min(spin / _MAX_SPIN, 1.0))
                obs_a[idx, 9]  = math.sin(angle_a)
                obs_a[idx, 10] = math.cos(angle_a)
                obs_a[idx, 11] = field.agent.linear_charge
                obs_a[idx, 12] = field.agent.angular_charge
                obs_a[idx, 13] = dist_opp_a / _FIELD_DIAG
                obs_a[idx, 14] = dy_opp_a * inv_opp_a   # sin do ângulo ao oponente
                obs_a[idx, 15] = max(-1.0, min(vbx / _MAX_LINEAR_SPEED, 1.0))
                obs_a[idx, 16] = max(-1.0, min(vby / _MAX_LINEAR_SPEED, 1.0))

                # ── obs_b (defensor) ───────────────────────────────────
                obs_b[idx, 0]  = dist_ab_b / _FIELD_DIAG
                obs_b[idx, 1]  = dy_ab_b * inv_ab_b
                obs_b[idx, 2]  = dx_ab_b * inv_ab_b
                obs_b[idx, 3]  = dist_bg_l / _FIELD_DIAG
                obs_b[idx, 4]  = dy_bg_l * inv_bg_l
                obs_b[idx, 5]  = dx_bg_l * inv_bg_l
                obs_b[idx, 6]  = min(speed_b, 1.0)
                obs_b[idx, 7]  = max(-1.0, min(ag_b.angular_velocity / _MAX_ANGULAR_VEL, 1.0))
                obs_b[idx, 8]  = max(-1.0, min(spin / _MAX_SPIN, 1.0))
                obs_b[idx, 9]  = math.sin(angle_b)
                obs_b[idx, 10] = math.cos(angle_b)
                obs_b[idx, 11] = field.agent_b.linear_charge
                obs_b[idx, 12] = field.agent_b.angular_charge
                obs_b[idx, 13] = dist_opp_b / _FIELD_DIAG
                obs_b[idx, 14] = dy_opp_b * inv_opp_b
                obs_b[idx, 15] = max(-1.0, min(vax / _MAX_LINEAR_SPEED, 1.0))
                obs_b[idx, 16] = max(-1.0, min(vay / _MAX_LINEAR_SPEED, 1.0))

                idx += 1
        return obs_a, obs_b

    # ------------------------------------------------------------------
    # Action application — dois conjuntos de ações, um por time
    # ------------------------------------------------------------------

    def apply_brain_actions(
        self,
        actions_a: np.ndarray,
        dt: float,
        actions_b: "np.ndarray | None" = None,
    ) -> None:
        self._apply_actions_for_team(actions_a, dt, is_b=False)
        if actions_b is not None:
            self._apply_actions_for_team(actions_b, dt, is_b=True)

    def _apply_actions_for_team(
        self,
        actions: np.ndarray,
        dt: float,
        is_b: bool,
    ) -> None:
        """Vectorized charge update + per-agent pymunk calls for one team."""

        # Snapshot current charges
        if is_b:
            lin_ch = np.array(
                [f.agent_b.linear_charge  for row in self.fields for f in row],
                dtype=np.float32,
            )
            ang_ch = np.array(
                [f.agent_b.angular_charge for row in self.fields for f in row],
                dtype=np.float32,
            )
        else:
            lin_ch = np.array(
                [f.agent.linear_charge  for row in self.fields for f in row],
                dtype=np.float32,
            )
            ang_ch = np.array(
                [f.agent.angular_charge for row in self.fields for f in row],
                dtype=np.float32,
            )

        lin_trig = actions[:, 2]
        ang_trig = actions[:, 5]
        lin_charging = lin_trig > 0.5
        ang_charging = ang_trig > 0.5

        lin_fire = ((~lin_charging) & (lin_ch > Agent.FIRE_THRESHOLD)) | (lin_charging & (lin_ch >= 1.0))
        ang_fire = ((~ang_charging) & (ang_ch > Agent.FIRE_THRESHOLD)) | (ang_charging & (ang_ch >= 1.0))

        delta = Agent.CHARGE_RATE * dt
        new_lin_ch = np.where(lin_charging, np.minimum(1.0, lin_ch + delta), lin_ch)
        new_ang_ch = np.where(ang_charging, np.minimum(1.0, ang_ch + delta), ang_ch)
        new_lin_ch = np.where(lin_fire, 0.0, new_lin_ch)
        new_ang_ch = np.where(ang_fire, 0.0, new_ang_ch)

        lin_snap_mag = (lin_ch * Agent.MAX_LINEAR_IMPULSE  * lin_fire).astype(np.float32)
        ang_snap_val = (ang_ch * Agent.MAX_ANGULAR_SNAP    * actions[:, 3] * ang_fire).astype(np.float32)

        idx = 0
        for row in self.fields:
            for field in row:
                ag   = field.agent_b if is_b else field.agent
                body = ag.body
                angle = body.angle

                dir_angle = angle + float(actions[idx, 0]) * math.pi
                dx = math.cos(dir_angle)
                dy = math.sin(dir_angle)

                nudge = float(actions[idx, 1])
                body.apply_force_at_world_point(
                    (dx * Agent.NUDGE_FORCE * nudge, dy * Agent.NUDGE_FORCE * nudge),
                    body.position,
                )

                snap = float(lin_snap_mag[idx])
                if snap > 0.0:
                    body.apply_impulse_at_world_point(
                        (dx * snap, dy * snap),
                        body.position,
                    )

                body.torque += Agent.NUDGE_TORQUE * float(actions[idx, 4])

                av_kick = float(ang_snap_val[idx])
                if av_kick != 0.0:
                    new_av = body.angular_velocity + av_kick
                    body.angular_velocity = max(
                        -ag.MAX_ANGULAR_VELOCITY,
                        min(ag.MAX_ANGULAR_VELOCITY, new_av),
                    )

                av = body.angular_velocity
                if abs(av) > ag.MAX_ANGULAR_VELOCITY:
                    body.angular_velocity = math.copysign(ag.MAX_ANGULAR_VELOCITY, av)

                ag.linear_charge  = float(new_lin_ch[idx])
                ag.angular_charge = float(new_ang_ch[idx])
                idx += 1

    # ------------------------------------------------------------------
    # HUD
    # ------------------------------------------------------------------

    def draw_hud(self, surface: pygame.Surface) -> None:
        hud_surf = pygame.Surface((WINDOW_W, _HUD_H), pygame.SRCALPHA)
        hud_surf.fill((*_C_HUD_BG, _HUD_ALPHA))
        surface.blit(hud_surf, (0, 0))

        progress = min(self.gen_frame / GEN_FRAMES, 1.0)
        bar_w    = int(WINDOW_W * progress)
        pygame.draw.rect(surface, _C_TIMER_MPTY, (0, _HUD_H - 3, WINDOW_W, 3))
        if bar_w > 0:
            pygame.draw.rect(surface, _C_TIMER_BAR, (0, _HUD_H - 3, bar_w, 3))

        fit_a       = float(self.fitness_a[self.leader_idx_a])
        fit_b       = float(self.fitness_b[self.leader_idx_b])
        rolling_avg = float(np.mean(self._fitness_history)) if self._fitness_history else 0.0
        g = self.generation
        if   g <= TUTORIAL_END: phase_tag = f"TUTORIAL  {g}/20"
        elif g <= HUNTER_END:   phase_tag = f"CACADOR   {g - TUTORIAL_END}/20"
        elif g <= CONE_END:     phase_tag = f"CONE      {g - HUNTER_END}/20"
        else:                   phase_tag = f"DUELO     Gen {g - CONE_END}"
        text = (
            f"  {phase_tag}   "
            f"[A] {fit_a:>9,.0f}   "
            f"[B] {fit_b:>9,.0f}   "
            f"Média(5g): {rolling_avg:>9,.0f}   "
            f"RecA: {self.best_fitness_ever_a:>9,.0f}   "
            f"RecB: {self.best_fitness_ever_b:>9,.0f}"
        )
        label = self._hud_font.render(text, True, _C_HUD_TEXT)
        surface.blit(label, (8, (_HUD_H - label.get_height()) // 2))

    # ------------------------------------------------------------------
    # Telemetry overlay — toggled by 'V' key
    # ------------------------------------------------------------------

    def draw_telemetry(self, surface: pygame.Surface) -> None:
        gx_r = int(_GOAL_RIGHT_POS[0])
        gy_r = int(_GOAL_RIGHT_POS[1])
        gx_l = int(_GOAL_LEFT_POS[0])
        gy_l = int(_GOAL_LEFT_POS[1])
        _BAR_W = 2
        _BAR_H = 8
        _BAR_GAP = 1
        _BAR_OFFSET_X = 6
        show_b = self._b_physical

        for row in self.fields:
            for field in row:
                r, c = field.row, field.col
                ap  = field.agent.body.position
                bp  = field.ball.body.position

                ag_scr     = _field_to_screen(ap.x, ap.y, r, c)
                bl_scr     = _field_to_screen(bp.x, bp.y, r, c)
                goal_r_scr = _field_to_screen(gx_r, gy_r, r, c)

                # Sensor lines — atacante sempre, B apenas quando no campo
                pygame.draw.line(surface, _C_AGENT_A, ag_scr, bl_scr)
                pygame.draw.line(surface, _C_TEL_BG,  bl_scr, goal_r_scr)
                pygame.draw.circle(surface, _C_GOAL, goal_r_scr, 3)

                if show_b:
                    abp = field.agent_b.body.position
                    agb_scr    = _field_to_screen(abp.x, abp.y, r, c)
                    goal_l_scr = _field_to_screen(gx_l,  gy_l,  r, c)
                    pygame.draw.line(surface, _C_AGENT_B, agb_scr, bl_scr)
                    pygame.draw.line(surface, _C_TEL_BG,  bl_scr,  goal_l_scr)
                    pygame.draw.circle(surface, _C_GOAL, goal_l_scr, 3)

                # Charge bars — atacante (azul) e defensor (vermelho, se presente)
                agents_to_draw = [(ag_scr, field.agent, _C_AGENT_A)]
                if show_b:
                    agents_to_draw.append((agb_scr, field.agent_b, _C_AGENT_B))
                for ag_scr_pos, agent_obj, bar_color in agents_to_draw:
                    lc = agent_obj.linear_charge
                    ac = agent_obj.angular_charge
                    bx0 = ag_scr_pos[0] + _BAR_OFFSET_X
                    by0 = ag_scr_pos[1] - _BAR_H // 2

                    pygame.draw.rect(surface, (20, 20, 20), (bx0, by0, _BAR_W, _BAR_H))
                    pygame.draw.rect(surface, (20, 20, 20), (bx0 + _BAR_W + _BAR_GAP, by0, _BAR_W, _BAR_H))

                    if lc > 0.0:
                        fh = max(1, round(lc * _BAR_H))
                        pygame.draw.rect(surface, bar_color, (bx0, by0 + _BAR_H - fh, _BAR_W, fh))
                    if ac > 0.0:
                        fh = max(1, round(ac * _BAR_H))
                        bx1 = bx0 + _BAR_W + _BAR_GAP
                        pygame.draw.rect(surface, _C_FOCUS, (bx1, by0 + _BAR_H - fh, _BAR_W, fh))
