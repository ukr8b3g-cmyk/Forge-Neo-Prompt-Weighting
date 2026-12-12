"""Job-local Value scaling for the native MOSS joint attention blocks."""
from contextlib import ExitStack

from .weights import Unsupported


class MossValues:
    def __init__(self, unet):
        model = getattr(getattr(unet, "model", None), "diffusion_model", None)
        if (type(model).__module__, type(model).__name__) != ("backend.nn.moss_image", "MOSSImage"):
            raise Unsupported("V-Scaling requires the native MOSS denoiser")
        if not callable(getattr(unet, "add_sampler_pre_cfg_function", None)):
            raise Unsupported("MOSS sampler does not support pre-CFG callbacks")
        self.model = model
        try:
            self.text_dim = model.text_embedder.proj.in_features
            self.projections = [(block.proj["qkv" if block.fused_qkv else "v"], block.fused_qkv)
                                for block in model.layers]
        except (AttributeError, KeyError, TypeError) as exc:
            raise Unsupported("unknown MOSS Value layout") from exc
        if not self.projections or any(not callable(getattr(layer, "register_forward_hook", None))
                                       for layer, _ in self.projections):
            raise Unsupported("MOSS Value projections unavailable")
        self.encoded = {}
        self.failure = None
        self.applied = False

    def remember(self, encoded, weights):
        """MOSS hands the encoder's first row to Forge as a view, without copying."""
        import torch

        if not isinstance(encoded, (tuple, list)) or not encoded:
            raise Unsupported("unexpected conditioning output")
        text = encoded[0]
        if (not isinstance(text, torch.Tensor) or text.ndim != 3 or text.shape[0] != 1
                or text.shape[-1] != self.text_dim or not text.is_floating_point() or not text.numel()):
            raise Unsupported("unexpected MOSS conditioning shape")
        if weights is not None:
            if len(weights) != text.shape[1] or any(not 0 <= w <= torch.finfo(text.dtype).max for w in weights):
                raise Unsupported("V-Scaling weight exceeds conditioning precision")
            key = (text.device, text.data_ptr())
            if key in self.encoded and self.encoded[key] != weights:
                raise Unsupported("ambiguous MOSS conditioning")
            self.encoded[key] = weights
        return encoded

    def bind(self, p):
        """Match the actual scheduled rows once. Keep the public embeddings at native width."""
        import torch

        seen = set()

        def row(schedule):
            if not isinstance(schedule, (list, tuple)) or len(schedule) != 1:
                raise Unsupported("V-Scaling requires static conditioning")
            text = getattr(schedule[0], "cond", None)
            if not isinstance(text, torch.Tensor) or text.ndim != 2 or text.shape[-1] != self.text_dim:
                raise Unsupported("unknown MOSS conditioning row")
            key = (text.device, text.data_ptr())
            weights = self.encoded.get(key)
            if weights is not None:
                if len(weights) != len(text):
                    raise Unsupported("V-Scaling token count changed")
                seen.add(key)
            return text, weights

        batch = getattr(getattr(p, "c", None), "batch", None)
        if not batch or any(len(group) != 1 for group in batch):
            raise Unsupported("V-Scaling requires one prompt per image")
        self.rows = ([row(getattr(group[0], "schedules", None)) for group in batch],
                     [row(schedule) for schedule in p.uc] if p.uc is not None else [])
        if not seen or seen != self.encoded.keys():
            raise Unsupported("could not match MOSS conditioning rows")
        self.encoded.clear()

    def _groups(self, cond, uncond):
        """Check Forge's batch_indices before using its cond_or_uncond order (including SLG)."""
        import torch

        groups = {}
        for role, items in enumerate((cond, uncond)):
            if not items:
                continue
            rows = self.rows[role]
            seen = set()
            for item in items:
                if item.get("control") is not None:
                    raise Unsupported("ControlNet owns MOSS conditioning")
                cross = item.get("model_conds", {}).get("c_crossattn")
                text = getattr(cross, "cond", None)
                indices = item.get("batch_indices", range(len(rows)))
                if (not isinstance(text, torch.Tensor) or text.ndim != 3 or len(text) != len(indices)
                        or (role, text.shape[1]) in groups):
                    raise Unsupported("unexpected MOSS batch grouping")
                weights = []
                for tensor, i in zip(text, indices):
                    if (not isinstance(i, int) or not 0 <= i < len(rows) or i in seen
                            or not torch.equal(tensor, rows[i][0])):
                        raise Unsupported("MOSS conditioning changed before sampling")
                    seen.add(i)
                    weights.append(rows[i][1])
                groups[role, text.shape[1]] = weights
            if len(seen) != len(rows):
                raise Unsupported("incomplete MOSS batch")
        return groups

    def pre_cfg(self, model, cond, uncond, x, timestep, options):
        # Modify only this step's options. A different wrapper, ControlNet or
        # a missing callback still receives a regular MOSS embedding.
        if not self.failure:
            if (getattr(model, "diffusion_model", None) is not self.model
                    or options.get("model_function_wrapper") is not None
                    or any(layer._forward_hooks for layer, _ in self.projections)):
                self.failure = "Standby — another extension owns MOSS sampling"
            else:
                try:
                    groups = self._groups(cond, uncond)
                except Unsupported as exc:
                    self.failure = f"V-Scaling bypassed — {exc}"
                else:
                    options = {**options, "model_function_wrapper": self.wrapper(groups)}
        return model, cond, uncond, x, timestep, options

    def wrapper(self, groups):
        def call(model_function, arguments):
            c, x, t = arguments["c"], arguments["input"], arguments["timestep"]
            if not self.failure:
                try:
                    text = c.get("c_crossattn")
                    if (getattr(text, "ndim", 0) != 3 or text.shape[-1] != self.text_dim
                            or c.get("control") is not None or x.ndim != 4):
                        raise Unsupported("unexpected MOSS sampling input")
                    length = text.shape[1]
                    rows = [row for role in arguments.get("cond_or_uncond", ())
                            for row in groups.get((role, length), ())]
                    if len(rows) != len(text) or len(rows) != len(x):
                        raise Unsupported("unexpected MOSS CFG order")
                    if any(row is not None for row in rows):
                        return self._scaled_call(model_function, x, t, c, rows, length)
                except Unsupported as exc:
                    self.failure = f"V-Scaling bypassed — {exc}"
            return model_function(x, t, **c)

        return call

    def _scaled_call(self, model_function, x, t, c, rows, length):
        import torch

        # Only touch the interval containing the selected tokens. Retain one
        # device-side check per active block and synchronize once per pass.
        changed = [i for row in rows if row is not None for i, w in enumerate(row) if w != 1]
        if not changed:
            return model_function(x, t, **c)
        first, end = min(changed), max(changed) + 1
        coeffs = [row[first:end] if row is not None else (1.0,) * (end - first) for row in rows]
        offset = x.shape[-2] * x.shape[-1]
        scale = None
        checks = []

        def hook(fused):
            def apply(_projection, _inputs, output):
                nonlocal scale
                if (not isinstance(output, torch.Tensor) or output.ndim != 3
                        or not output.is_floating_point() or output.shape[:2] != (len(rows), offset + length)
                        or not output.shape[2] or (fused and output.shape[2] % 3)):
                    raise Unsupported("unexpected MOSS Value shape")
                start = 2 * (output.shape[2] // 3) if fused else 0
                values = output[:, offset + first:offset + end, start:]
                if scale is None or scale.device != values.device or scale.dtype != values.dtype:
                    if max(map(max, coeffs)) > torch.finfo(values.dtype).max:
                        raise Unsupported("V-Scaling weight exceeds Value precision")
                    scale = values.new_tensor(coeffs).unsqueeze(-1)
                weighted = values * scale
                valid = torch.isfinite(weighted)
                checks.append(valid.all())
                values.copy_(torch.where(valid, weighted, values))
            return apply

        with ExitStack() as hooks:
            callbacks = {False: hook(False), True: hook(True)}
            for layer, fused in self.projections:
                handle = layer.register_forward_hook(callbacks[fused])
                hooks.callback(handle.remove)
            output = model_function(x, t, **c)
        if not checks:
            self.failure = "V-Scaling bypassed — no active Value projection"
        elif not torch.stack(checks).all():
            raise Unsupported("non-finite MOSS Value")
        else:
            self.applied = True
        return output

    def prepare_sampling(self, p, report_applied, report_fallback):
        original = p.sample

        def sample(*args, **kwargs):
            if vars(p).get("sample") is not sample:
                report_fallback("Standby — sampling already in use")
                return original(*args, **kwargs)
            del p.sample
            vars(p).pop("_neo_pw_sample", None)
            with ExitStack() as cleanup:
                p._neo_pw_values = (self, cleanup)
                cleanup.callback(vars(p).pop, "_neo_pw_values", None)
                result = original(*args, **kwargs)
            if self.failure and self.applied:
                report_fallback(f"Partial V-Scaling — earlier passes retained. {self.failure}")
            elif self.failure or not self.applied:
                report_fallback(self.failure or "V-Scaling bypassed — sampler did not apply weights")
            else:
                report_applied()
            return result

        p._neo_pw_sample = p.sample = sample

    def install(self, p, cleanup):
        objects = p.sd_model.forge_objects
        unet = objects.unet
        if (getattr(unet.model, "diffusion_model", None) is not self.model
                or not callable(getattr(unet, "add_sampler_pre_cfg_function", None))):
            self.failure = "Standby — MOSS sampler changed"
            return
        clone = unet.clone()

        def pre_cfg(*args):
            return self.pre_cfg(*args)

        clone.add_sampler_pre_cfg_function(pre_cfg)
        objects.unet = clone

        def restore():
            current = p.sd_model.forge_objects
            if current is objects and current.unet is clone:
                current.unet = unet
            # SLG or another extension may have cloned the patcher since install.
            for patcher in (clone, current.unet):
                callbacks = patcher.model_options.get("sampler_pre_cfg_function", [])
                if pre_cfg in callbacks:
                    callbacks.remove(pre_cfg)

        cleanup.callback(restore)
