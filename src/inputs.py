import torch
from pymonntorch import *
from conex import *


class SharedOUCurrent(Behavior):
    def initialize(self, neurons):
        self.base = self.parameter("base", 20.0)
        self.t_on = self.parameter("t_on", 0.0)
        self.t_off = self.parameter("t_off", None)        # None = never switched off
        self.sigma = self.parameter("sigma", 5.0)
        self.tau = self.parameter("tau", 20.0)
        self.private = self.parameter("private_sigma", 5.0)
        self.z = 0.0
        self.drive_history = []

    def forward(self, neurons):
        dt = neurons.network.dt
        t = neurons.network.iteration * dt
        if t < self.t_on or (self.t_off is not None and t >= self.t_off):
            self.drive_history.append(0.0)               # window closed: no input
            return
        noise = torch.randn(1, device=neurons.I.device).item()
        self.z += (-self.z / self.tau) * dt + self.sigma * (2.0 * dt / self.tau) ** 0.5 * noise
        drive = self.base + self.z
        self.drive_history.append(drive)
        neurons.I += drive + self.private * torch.randn_like(neurons.I)
class RandomInitVoltage(Behavior):
    def initialize(self, neurons):
        std = self.parameter("std", 5.0)
        device = neurons.I.device if hasattr(neurons, "I") and hasattr(neurons.I, "device") else "cpu"
        v = torch.as_tensor(neurons.v, dtype=torch.float32, device=device)
        if v.ndim == 0:
            v = v.expand(neurons.size).clone()
        neurons.v = v + std * torch.randn_like(v)