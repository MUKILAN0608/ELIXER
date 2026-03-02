import numpy as np

from simulator.physiology import (
    initialize_patient,
    initialize_buffers,
    update_patient,
)
from simulator.variability import patient_parameters


class TraumaDigitalTwin:
    """
    ELIXIR Digital Trauma Patient
    Research-grade RL simulation wrapper
    """

    def __init__(self):
        self.params = patient_parameters()
        self.buffers = initialize_buffers()
        self.reset()

    def reset(self):
        self.state = initialize_patient()
        self.time_step = 0
        return self.get_state()

    def decode_action(self, action_id):
        action_map = {
            0: {"fluid": 0, "vaso": 0.0, "transfusion": 0, "fio2": 21},
            1: {"fluid": 500, "vaso": 0.0, "transfusion": 0, "fio2": 30},
            2: {"fluid": 800, "vaso": 0.1, "transfusion": 0, "fio2": 40},
            3: {"fluid": 300, "vaso": 0.2, "transfusion": 1, "fio2": 60},
            4: {"fluid": 0, "vaso": 0.3, "transfusion": 1, "fio2": 80},
            5: {"fluid": 600, "vaso": 0.2, "transfusion": 2, "fio2": 100},
        }
        return action_map.get(int(action_id), action_map[0])

    def step(self, action):
        treatment = self.decode_action(action)

        self.state = update_patient(
            self.state,
            treatment,
            self.buffers,
            self.params,
        )

        self.time_step += 1

        bp = self.state["bp"]
        spo2 = self.state["spo2"]
        mortality = self.state["mortality_risk"]

        done = (
            bp < 45
            or spo2 < 65
            or mortality > 0.9
            or self.time_step > 120
        )

        return self.get_state(), done

    def get_state(self):
        s = self.state
        shock_index = s["hr"] / max(s["bp"], 1)

        return np.array([
            s["bp"],
            s["hr"],
            s["spo2"],
            s["lactate"],
            s["blood_loss"],
            s["gcs"],
            s["urine_output"],
            s["organ_stress"],
            s["reserve"],
            s["microcirculation"],
            shock_index,
            s["mortality_risk"],
        ], dtype=np.float32)
