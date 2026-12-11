import torch
from pymonntorch import *
from conex import *




class RandomConnectivity(Behavior):
    def initialize(self, synapses):
        p = self.parameter("p", 1.0)
        w = synapses.weights
        mask = torch.rand(w.shape, device=w.device) < p
        if synapses.src is synapses.dst:         # no self-connections
            mask.fill_diagonal_(False)
        with torch.no_grad():
            w.clamp_(min=0.0)
            w.mul_(mask.to(w.dtype))
        synapses.connection_mask = mask


def make_synapse(net, src, dst, p, weight_mode, coef):
    base = prioritize_behaviors([
        SynapseInit(),
        WeightInitializer(mode=weight_mode),
        SimpleDendriticInput(current_coef=coef),
    ])
    return SynapseGroup(net=net, src=src, dst=dst, tag="Proximal",behavior=base | {max(base) + 1: RandomConnectivity(p=p)})