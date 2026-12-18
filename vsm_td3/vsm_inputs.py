"""Episode inputs for the VSM study. Times in the simulator remain in seconds."""
from dataclasses import dataclass

def remaining_time_feature(seconds):
    return max(0.0, float(seconds)) / 10.0

@dataclass(frozen=True)
class VSMInputs:
    p_set1: float
    conductance: float
    susceptance: float
    horizon_s: int
    load_error: float
    fault_g: float
    duration_s: float

    @property
    def actual_g(self):
        return self.conductance + self.load_error

    def request(self):
        return ','.join(map(str, (self.p_set1, self.conductance, self.susceptance,
                                  self.horizon_s, self.actual_g, self.fault_g, self.duration_s)))

    @classmethod
    def sample(cls, rng, *, susceptance=1.0):
        # Fault must clear between the 1 s and 2 s observations.
        duration = rng.normal(.20, .02)
        while not 0 < duration < 1:
            duration = rng.normal(.20, .02)
        return cls(float(rng.uniform(0.50, 1.00)),
                   float(rng.uniform(2.55, 2.605)),
                   float(susceptance),
                   min(30, max(10, round(rng.normal(20, 3)))),
                   float(rng.normal(0, .005)), float(rng.uniform(15, 25)), float(duration))

    def time_feature(self, elapsed_s):
        return remaining_time_feature(self.horizon_s - elapsed_s)
