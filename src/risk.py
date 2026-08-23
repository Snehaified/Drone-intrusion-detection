"""
Stage 4: Risk Analysis

Deliberately rule-based and explainable rather than a learned black-box
risk classifier. In a safety-critical framing (airport operations), an
auditable "why was this flagged red" answer matters more than squeezing
out extra accuracy from an opaque model — and it's easier to defend in
an interview.

Risk = f(distance to restricted zone, predicted time-to-intrusion,
         detection confidence / track stability)
"""

from dataclasses import dataclass
from enum import Enum
from shapely.geometry import Point, Polygon


class RiskLevel(Enum):
    LOW = "green"
    MEDIUM = "yellow"
    HIGH = "red"


@dataclass
class RestrictedZone:
    name: str
    polygon: Polygon  # e.g. runway approach corridor, no-fly buffer

    @classmethod
    def from_points(cls, name: str, points: list[tuple[float, float]]):
        return cls(name=name, polygon=Polygon(points))


class RiskAnalyzer:
    def __init__(self, zones: list[RestrictedZone], time_to_intrusion_thresholds: tuple[float, float] = (10.0, 30.0)):
        """
        time_to_intrusion_thresholds: (high_risk_seconds, medium_risk_seconds)
        e.g. (10, 30) => <10s to intrusion = HIGH, <30s = MEDIUM, else LOW
        """
        self.zones = zones
        self.high_thresh, self.med_thresh = time_to_intrusion_thresholds

    def time_to_intrusion(self, predicted_trajectory: list[tuple[float, float]], fps: float = 30.0) -> tuple[float | None, str | None]:
        """
        Walk the predicted trajectory and find the first timestep where the
        point falls inside any restricted zone. Returns (seconds, zone_name)
        or (None, None) if no intrusion predicted within the horizon.
        """
        for i, (x, y) in enumerate(predicted_trajectory):
            pt = Point(x, y)
            for zone in self.zones:
                if zone.polygon.contains(pt):
                    return i / fps, zone.name
        return None, None

    def assess(self, predicted_trajectory: list[tuple[float, float]], track_confidence: float = 1.0, fps: float = 30.0) -> dict:
        tti, zone_name = self.time_to_intrusion(predicted_trajectory, fps)

        if tti is None:
            level = RiskLevel.LOW
        elif tti < self.high_thresh:
            level = RiskLevel.HIGH
        elif tti < self.med_thresh:
            level = RiskLevel.MEDIUM
        else:
            level = RiskLevel.LOW

        # Downweight risk slightly for low-confidence/unstable tracks
        # (avoids flashing red on a flickering detection)
        if track_confidence < 0.5 and level == RiskLevel.HIGH:
            level = RiskLevel.MEDIUM

        return {
            "risk_level": level.value,
            "time_to_intrusion_sec": tti,
            "zone": zone_name,
            "track_confidence": track_confidence,
        }


def example_airport_zones() -> list[RestrictedZone]:
    """
    Placeholder geometry for a mock airport — replace with real runway
    approach-corridor coordinates (in pixel or geo-referenced space,
    depending on whether you calibrate the camera) once you pick a scenario.
    """
    runway_corridor = RestrictedZone.from_points(
        "runway_approach",
        [(400, 0), (600, 0), (600, 720), (400, 720)],
    )
    perimeter_buffer = RestrictedZone.from_points(
        "perimeter_buffer",
        [(200, 0), (800, 0), (800, 720), (200, 720)],
    )
    return [runway_corridor, perimeter_buffer]
