import torch
from pymonntorch import *
from conex import *




#  base = step current added at t_on 
#  t_on = time to turn on base 
#  sigma = amplitude of the shared Ornstein–Uhlenbeck noise z
#   tau = relaxation time of z 
# private_sigma = std deviation pre-neuron gussain noise add at every step 

class SharedOUCurrent(Behavior):

    def initialize(self, neurons):
        self.base = self.parameter("base", 18.0)
        self.t_on = self.parameter("t_on", 5.0)
        self.sigma = self.parameter("sigma", 3.0)         
        self.tau = self.parameter("tau", 10.0)             
        self.private = self.parameter("private_sigma", 5.0)
        self.z = 0.0
        self.drive_history = []

    def forward(self, neurons):
        dt = neurons.network.dt
        t = neurons.network.iteration * dt
        self.z += -dt * self.z / self.tau + self.sigma * (2 * dt / self.tau) ** 0.5 * torch.randn(1).item()
        drive = (self.base if t >= self.t_on else 0.0) + self.z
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