import math
import pymunk
from agent import Agent, AGENT_COLLISION_TYPE, AGENT_B_COLLISION_TYPE
from ball import Ball, BALL_COLLISION_TYPE

_BORDER_THICKNESS = 25  # must exceed max vertex displacement per frame (~13.4 u @ side=100, omega_eq=13.9)
_BORDER_ELASTICITY = 0.8
_BORDER_FRICTION = 0.5

# Fallback spawn positions (used when no rng is provided)
_AGENT_START      = (300,  500)   # Atacante nasce à esquerda
_AGENT_B_START    = (1300, 500)   # Defensor nasce à direita, perto do gol
_BALL_START       = (800,  500)   # Bola começa no centro
_AGENT_B_OFFSCREEN = (-2000.0, 500.0)  # Posição off-field para B ausente (TUTORIAL/CAÇADOR)

# Randomized spawn ranges
_BALL_X_MIN,    _BALL_X_MAX    =  600.0, 1100.0
_BALL_Y_MIN,    _BALL_Y_MAX    =  100.0,  900.0
_AGENT_X_MIN,   _AGENT_X_MAX   =  150.0,  700.0   # Atacante — lado esquerdo
_AGENT_Y_MIN,   _AGENT_Y_MAX   =  100.0,  900.0
_AGENT_B_X_MIN, _AGENT_B_X_MAX = 1100.0, 1500.0   # Defensor — lado direito
_AGENT_B_Y_MIN, _AGENT_B_Y_MAX =  100.0,  900.0


class SimulationField:
    WIDTH = 1600
    HEIGHT = 1000

    def __init__(self, row: int, col: int) -> None:
        self.row = row
        self.col = col

        self.space = pymunk.Space()
        self.space.damping = 0.5
        self.space.gravity = (0, 0)

        self._add_borders()
        self.agent   = Agent(self.space, _AGENT_START,   AGENT_COLLISION_TYPE)
        self.agent_b = Agent(self.space, _AGENT_B_START, AGENT_B_COLLISION_TYPE)
        self.ball = Ball(self.space, _BALL_START)
        self._register_collision_handlers()

        self.impact_bonus:   float = 0.0   # bônus de impacto bola→atacante
        self.impact_bonus_b: float = 0.0   # bônus de impacto bola→defensor
        self.agents_colliding: bool = False  # colisão A↔B sem bola por perto

        self.ball_spawn_x: float = _BALL_START[0]
        self.ball_spawn_y: float = _BALL_START[1]

        self.attacker_scored: bool = False   # gol na trave direita
        self.defender_scored: bool = False   # gol na trave esquerda

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _add_borders(self) -> None:
        sb = self.space.static_body
        W, H, T = self.WIDTH, self.HEIGHT, _BORDER_THICKNESS
        segments = [
            pymunk.Segment(sb, (0, 0), (W, 0), T),       # bottom
            pymunk.Segment(sb, (0, H), (W, H), T),        # top
            pymunk.Segment(sb, (0, 0), (0, H), T),        # left
            pymunk.Segment(sb, (W, 0), (W, H), T),        # right
        ]
        for seg in segments:
            seg.elasticity = _BORDER_ELASTICITY
            seg.friction = _BORDER_FRICTION
        self.space.add(*segments)

    def _register_collision_handlers(self) -> None:
        field_ref = self

        def on_agent_a_ball(arbiter, space, data):
            angular_vel = 0.0
            for sh in arbiter.shapes:
                if sh.collision_type == AGENT_COLLISION_TYPE:
                    angular_vel = sh.body.angular_velocity
                elif sh.collision_type == BALL_COLLISION_TYPE:
                    bv = sh.body.velocity
                    field_ref.impact_bonus += math.sqrt(bv.x ** 2 + bv.y ** 2)
            field_ref.ball.spin += 0.30 * angular_vel

        def on_agent_b_ball(arbiter, space, data):
            angular_vel = 0.0
            for sh in arbiter.shapes:
                if sh.collision_type == AGENT_B_COLLISION_TYPE:
                    angular_vel = sh.body.angular_velocity
                elif sh.collision_type == BALL_COLLISION_TYPE:
                    bv = sh.body.velocity
                    field_ref.impact_bonus_b += math.sqrt(bv.x ** 2 + bv.y ** 2)
            field_ref.ball.spin += 0.30 * angular_vel

        def on_agent_a_agent_b(arbiter, space, data):
            field_ref.agents_colliding = True

        self.space.on_collision(AGENT_COLLISION_TYPE,   BALL_COLLISION_TYPE,     post_solve=on_agent_a_ball)
        self.space.on_collision(AGENT_B_COLLISION_TYPE, BALL_COLLISION_TYPE,     post_solve=on_agent_b_ball)
        self.space.on_collision(AGENT_COLLISION_TYPE,   AGENT_B_COLLISION_TYPE,  post_solve=on_agent_a_agent_b)

    # ------------------------------------------------------------------
    # Per-frame update
    # ------------------------------------------------------------------

    def step(self, dt: float) -> None:
        self.ball.apply_magnus_force(dt)
        self.space.step(dt)
        self.agent.update_stability()
        self.agent_b.update_stability()

    # ------------------------------------------------------------------
    # Reset to initial state
    # ------------------------------------------------------------------

    def reset(self, rng: "object | None" = None, include_b: bool = True) -> None:
        if rng is not None:
            bx  = float(rng.uniform(_BALL_X_MIN,  _BALL_X_MAX))
            by  = float(rng.uniform(_BALL_Y_MIN,  _BALL_Y_MAX))
            ax  = float(rng.uniform(_AGENT_X_MIN, _AGENT_X_MAX))
            ay  = float(rng.uniform(_AGENT_Y_MIN, _AGENT_Y_MAX))
            if include_b:
                bax     = float(rng.uniform(_AGENT_B_X_MIN, _AGENT_B_X_MAX))
                bay     = float(rng.uniform(_AGENT_B_Y_MIN, _AGENT_B_Y_MAX))
                angle_b = float(rng.uniform(0.0, 2.0 * math.pi))
            else:
                bax, bay = _AGENT_B_OFFSCREEN
                angle_b  = 0.0
            angle_a = float(rng.uniform(0.0, 2.0 * math.pi))
        else:
            bx, by  = _BALL_START
            ax, ay  = _AGENT_START
            angle_a = 0.0
            if include_b:
                bax, bay = _AGENT_B_START
                angle_b  = 0.0
            else:
                bax, bay = _AGENT_B_OFFSCREEN
                angle_b  = 0.0

        self.ball_spawn_x = bx
        self.ball_spawn_y = by

        for body, px, py, ang in (
            (self.agent.body,   ax,  ay,  angle_a),
            (self.agent_b.body, bax, bay, angle_b),
        ):
            body.position         = (px, py)
            body.velocity         = (0.0, 0.0)
            body.angular_velocity = 0.0
            body.angle            = ang

        bl_body = self.ball.body
        bl_body.position         = (bx, by)
        bl_body.velocity         = (0.0, 0.0)
        bl_body.angular_velocity = 0.0
        self.ball.spin           = 0.0

        self.agent.linear_charge    = 0.0
        self.agent.angular_charge   = 0.0
        self.agent_b.linear_charge  = 0.0
        self.agent_b.angular_charge = 0.0
        self.impact_bonus           = 0.0
        self.impact_bonus_b         = 0.0
        self.agents_colliding       = False
