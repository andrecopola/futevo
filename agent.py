import math
import pymunk

AGENT_COLLISION_TYPE   = 1
AGENT_B_COLLISION_TYPE = 3


def _equilateral_vertices(side: float) -> list[tuple[float, float]]:
    """Equilateral triangle vertices centered at (0, 0), one tip pointing up."""
    R = side / math.sqrt(3)  # circumradius
    return [
        (0.0, R),
        (-side / 2.0, -R / 2.0),
        (side / 2.0, -R / 2.0),
    ]


class Agent:
    SIDE_LENGTH = 100.0
    MASS = 10.0
    ELASTICITY = 0.5
    FRICTION = 0.7
    MAX_ANGULAR_VELOCITY = 15.0   # rad/s — safety cap (omega_eq@side=100 is 13.9)

    # ── Dual-motor charge / snap constants ────────────────────────
    CHARGE_RATE        = 1.5       # charge units per second (full charge in ~0.67 s)
    FIRE_THRESHOLD     = 0.01      # minimum charge needed to trigger a snap
    STABILITY_COEFF    = 0.25      # extra velocity attenuation per unit of charge
    MAX_LINEAR_IMPULSE = 10_000.0  # impulse applied at full linear snap
    MAX_ANGULAR_SNAP   = 18.0      # rad/s added at full angular snap (capped below)
    NUDGE_FORCE        = 10_000.0  # continuous low-intensity linear force
    NUDGE_TORQUE       = 15_000.0  # continuous low-intensity torque

    def __init__(
        self,
        space: pymunk.Space,
        position: tuple,
        collision_type: int = AGENT_COLLISION_TYPE,
    ) -> None:
        vertices = _equilateral_vertices(self.SIDE_LENGTH)
        moment = pymunk.moment_for_poly(self.MASS, vertices)
        body = pymunk.Body(self.MASS, moment)
        body.position = position
        shape = pymunk.Poly(body, vertices, radius=6)
        shape.elasticity = self.ELASTICITY
        shape.friction = self.FRICTION
        shape.collision_type = collision_type
        self.body = body
        self.shape = shape
        self.linear_charge:  float = 0.0
        self.angular_charge: float = 0.0
        space.add(body, shape)

    # ------------------------------------------------------------------
    # Keyboard / direct control (unchanged API)
    # ------------------------------------------------------------------

    def apply_action(self, force_vector: tuple, torque_value: float) -> None:
        """Direct force + torque — used by keyboard override."""
        self.body.apply_force_at_world_point(force_vector, self.body.position)
        self.body.torque += torque_value
        av = self.body.angular_velocity
        if abs(av) > self.MAX_ANGULAR_VELOCITY:
            self.body.angular_velocity = math.copysign(self.MAX_ANGULAR_VELOCITY, av)

    # ------------------------------------------------------------------
    # Stability mechanic — called AFTER space.step() each frame
    # ------------------------------------------------------------------

    def update_stability(self) -> None:
        if self.linear_charge > 1e-6:
            factor = 1.0 - self.linear_charge * self.STABILITY_COEFF
            v = self.body.velocity
            self.body.velocity = (v.x * factor, v.y * factor)
        if self.angular_charge > 1e-6:
            factor = 1.0 - self.angular_charge * self.STABILITY_COEFF
            self.body.angular_velocity *= factor
