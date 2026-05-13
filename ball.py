import math
import pymunk

BALL_COLLISION_TYPE = 2


class Ball:
    RADIUS = 5
    MASS = 1.0
    ELASTICITY = 0.8
    FRICTION = 0.3
    MAGNUS_K = 0.01

    def __init__(self, space: pymunk.Space, position: tuple) -> None:
        body = pymunk.Body()
        body.position = position
        shape = pymunk.Circle(body, self.RADIUS)
        shape.mass = self.MASS
        shape.elasticity = self.ELASTICITY
        shape.friction = self.FRICTION
        shape.collision_type = BALL_COLLISION_TYPE
        self.body = body
        self.shape = shape
        self.spin: float = 0.0
        space.add(body, shape)

    def apply_magnus_force(self, dt: float) -> None:
        vx, vy = self.body.velocity
        speed = math.sqrt(vx * vx + vy * vy)
        if speed < 1e-6:
            return
        # Perpendicular to velocity (90° CCW): lateral drift from spin
        perp_x = -vy / speed
        perp_y = vx / speed
        magnitude = self.spin * speed * self.MAGNUS_K
        self.body.apply_force_at_world_point(
            (perp_x * magnitude, perp_y * magnitude),
            self.body.position,
        )
        self.spin *= 0.99  # gradual spin decay
