from types import MethodType


def model_for(spec, group):
    import model_config
    from normalization_controls import unnormalized_preactivation
    net = model_config.build_model(group)
    for encoder in (net.branch1, net.branch2, net.trunk):
        if spec.endswith("_raw"):
            encoder.hidden_preactivation = MethodType(unnormalized_preactivation, encoder)
        if spec.endswith("_fixed"):
            for gate in encoder.h_params:
                gate.data.zero_()
                gate.requires_grad_(False)
    return net


def split_adam(net, group, base, projection):
    import torch
    weights = [encoder.output_layer.weight for encoder in (net.branch1, net.branch2, net.trunk)]
    ids = {id(p) for p in weights}
    named = dict(net.named_parameters())
    rest = [p for p in named.values() if id(p) not in ids]
    opts = [torch.optim.Adam(weights, lr=projection), torch.optim.Adam(rest, lr=base)]
    return opts, dict(projection_adam=[n for n,p in named.items() if id(p) in ids],
                      other_adam=[n for n,p in named.items() if id(p) not in ids],
                      projection_lr=projection, base_lr=base)


