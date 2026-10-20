"""Inspect offload placeholders without loading a model or importing torch."""


def _offload_hooks(hook):
    if getattr(hook, 'offload', False):
        yield hook
    for child in getattr(hook, 'hooks', ()):
        yield from _offload_hooks(child)


def check_parameter_storage(model):
    """Accept meta parameters only when an offload hook has real backing data."""
    offloaded = []
    for name, parameter in model.named_parameters():
        if not parameter.is_meta:
            continue
        parts = name.split('.')
        backed = False
        # A hook can belong to the immediate module or an ancestor that places
        # its submodules. Its weight-map names are relative to that module.
        for length in range(len(parts) - 1, -1, -1):
            module_name = '.'.join(parts[:length])
            module = model.get_submodule(module_name) if module_name else model
            relative_name = '.'.join(parts[length:])
            for hook in _offload_hooks(getattr(module, '_hf_hook', None)):
                weights = getattr(hook, 'weights_map', None)
                if weights is None or relative_name not in weights:
                    continue
                value = weights[relative_name]
                if (not getattr(value, 'is_meta', True)
                        and value.shape == parameter.shape and value.dtype == parameter.dtype):
                    backed = True
                    break
            if backed:
                break
        if not backed:
            raise RuntimeError('Meta parameter has no materialized offload backing: ' + name)
        offloaded.append(name)
    return offloaded
