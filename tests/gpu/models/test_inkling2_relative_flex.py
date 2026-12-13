#!/usr/bin/env python
"""Inkling 2 on ``inkling2_relative_flex``: the tiny model's logits and parameter gradients match the eager path on a
batch whose rows outrun the sliding window and the relative extent and one of which is left-padded, at 48 and at 300
tokens; a packed row of three documents scores each document as that document alone, in its logits and its gradients;
the tiny Inkling-2-Mini, whose looped layers run three times, does both at 48 tokens;
one Inkling-2-Small attention call at 8,192 tokens runs forward and backward faster and in less memory than eager; and
at 2,048 tokens its bf16 gradients are no further from the fp64 eager attention's than the bf16 eager attention's."""

import math
import os
import time
from contextlib import contextmanager
from statistics import median
from unittest import TestCase, mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.hardware import detect_gpu_model
from halo.models.attention import inkling2_relative_flex as entry
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.attention.inkling2_training import admission, checkpoint
from halo.models.attention.inkling2_training.normalization import normalization_bound
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
# Past FlexAttention's 128-token tile, where a row's block mask has partial, full and empty blocks.
SEVERAL_TILES = 300
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4


def _model(family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(DEV)


def _use(model, attn_implementation: str) -> None:
    model.config._attn_implementation = attn_implementation


def _forward_backward(model, input_ids, **kwargs):
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    mask = kwargs.get("attention_mask")
    weights = torch.ones_like(logits[..., 0]) if mask is None else mask.to(logits.dtype)
    (logits.float().square().mean(-1) * weights).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


def _max_gap(a: dict, b: dict) -> tuple[str, float]:
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    gaps = {name: ((a[name] - b[name]).abs().max() / b[name].abs().max().clamp(min=1e-6)).item() for name in a}
    worst = max(gaps, key=gaps.get)
    return worst, gaps[worst]


def check_matches_eager(length: int = LENGTH, family: str = "inkling2_text") -> None:
    model = _model(family)
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device=DEV, generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    _use(model, "eager")
    eager_logits, eager_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    _use(model, INKLING2_RELATIVE_FLEX)
    flex_logits, flex_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    real = attention_mask.bool()
    gap = ((flex_logits - eager_logits)[real].abs().max() / eager_logits[real].abs().max()).item()
    name, grad_gap = _max_gap(flex_grads, eager_grads)
    log(f"  logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"logits differ from eager by {gap:.2e}"
    assert grad_gap < TOLERANCE, f"{name} gradient differs from eager by {grad_gap:.2e}"


def check_packed_documents_stay_apart(family: str = "inkling2_text") -> None:
    model = _model(family)
    _use(model, INKLING2_RELATIVE_FLEX)
    generator = torch.Generator(device=DEV).manual_seed(2)
    documents = [torch.randint(3, model.config.vocab_size, (1, n), device=DEV, generator=generator) for n in DOCUMENTS]
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS]).unsqueeze(0)
    packed_logits, packed_grads = _forward_backward(model, torch.cat(documents, dim=1), position_ids=position_ids)

    alone_logits, alone_grads = [], {}
    for document in documents:
        logits, grads = _forward_backward(model, document)
        alone_logits.append(logits)
        for name, grad in grads.items():
            alone_grads[name] = alone_grads.get(name, 0) + grad
    alone = torch.cat(alone_logits, dim=1)
    gap = ((packed_logits - alone).abs().max() / alone.abs().max()).item()
    name, grad_gap = _max_gap(packed_grads, alone_grads)
    log(f"  packed vs alone: logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"a packed document's logits differ from the document alone by {gap:.2e}"
    assert grad_gap < TOLERANCE, (
        f"{name} gradient of the packed row differs from the documents alone by {grad_gap:.2e}"
    )


class _Layer(torch.nn.Module):
    num_key_value_groups = 6
    training = True


def _eager_attention(query, key, value, relative, sinks) -> torch.Tensor:
    """The eager path of one full-attention call: the dense relative bias gathered per distance, under a causal
    mask. Returns ``[B, Q, H, D]``."""
    length, extent = query.shape[2], relative.shape[-1]
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(1, query.shape[1], -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    causal = torch.full((length, length), float("-inf"), device=query.device, dtype=query.dtype).triu(1)[None, None]
    layer = _Layer()
    layer.num_key_value_groups = query.shape[1] // key.shape[1]
    out, _ = inkling2_modeling.eager_attention_forward(
        layer, query, key, value, causal, scaling=query.shape[-1] ** -0.5, position_bias=bias, sinks=sinks
    )
    return out


def _flex_attention(query, key, value, relative, sinks) -> torch.Tensor:
    out, _ = inkling2_relative_flex_attention(
        _Layer(), query, key, value, None, scaling=query.shape[-1] ** -0.5, position_bias=relative, sinks=sinks
    )
    return out


def _time_and_peak(fn) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 3 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def check_speed_and_memory() -> None:
    """One full-attention call at Inkling-2-Small's shape: 48 query and 8 KV heads of 128, relative extent 1024, a
    sink per query; bf16, forward and backward."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 8192
    generator = torch.Generator(device=DEV).manual_seed(3)

    def tensor(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()

    q, k, v = (
        tensor(1, heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
    )
    rel = tensor(1, heads, length, extent)
    sinks = tensor(1, heads, length, 1)
    positions = torch.arange(length, device=DEV)
    causal = torch.full((length, length), float("-inf"), device=DEV, dtype=torch.bfloat16).triu(1)[None, None]
    layer = _Layer()

    def eager():
        distance = positions[:, None] - positions[None, :]
        index = distance.clamp(0, extent - 1)[None, None].expand(1, heads, -1, -1)
        bias = rel.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
        out, _ = inkling2_modeling.eager_attention_forward(
            layer, q, k, v, causal, scaling=head_dim**-0.5, position_bias=bias, sinks=sinks
        )
        out.float().square().mean().backward()

    def flex():
        out, _ = inkling2_relative_flex_attention(
            layer, q, k, v, None, scaling=head_dim**-0.5, position_bias=rel, sinks=sinks
        )
        out.float().square().mean().backward()

    times = {}
    for name, fn in (("eager", eager), ("flex", flex)):
        times[name] = _time_and_peak(fn)
        q.grad = k.grad = v.grad = rel.grad = sinks.grad = None
    log(
        f"  8,192 tokens fwd+bwd: eager {times['eager'][0]:.1f} ms / {times['eager'][1]:.1f} GiB peak, "
        f"flex {times['flex'][0]:.1f} ms / {times['flex'][1]:.1f} GiB peak"
    )
    assert times["flex"][0] < times["eager"][0], "flex is slower than eager"
    assert times["flex"][1] < times["eager"][1], "flex peaks above eager"


def check_bf16_against_fp64() -> None:
    """One full-attention call at Inkling-2-Small's head shape (48 query and 8 KV heads of 128, relative extent 1024),
    2,048 tokens. The bf16 kernel call takes ``_KERNEL_OPTIONS``, which the fp32 tiny model does not reach."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 2048
    generator = torch.Generator(device=DEV).manual_seed(4)
    shapes = {
        "query": (1, heads, length, head_dim),
        "key": (1, kv_heads, length, head_dim),
        "value": (1, kv_heads, length, head_dim),
        "relative": (1, heads, length, extent),
        "sinks": (1, heads, length, 1),
    }
    reference_inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator)
        for name, shape in shapes.items()
    }

    def output_and_gradients(attention, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        inputs = {name: tensor.to(dtype).detach().requires_grad_() for name, tensor in reference_inputs.items()}
        out = attention(**inputs)
        out.double().square().mean().backward()
        return {"output": out.detach().double(), **{name: tensor.grad.double() for name, tensor in inputs.items()}}

    reference = output_and_gradients(_eager_attention, torch.float64)
    errors = {}
    for label, attention in (("eager", _eager_attention), ("flex", _flex_attention)):
        got = output_and_gradients(attention, torch.bfloat16)
        errors[label] = {
            name: ((got[name] - reference[name]).norm() / reference[name].norm()).item() for name in reference
        }
        del got
    for name in reference:
        log(f"  bf16 vs fp64, {name}: eager {errors['eager'][name]:.2e}, flex {errors['flex'][name]:.2e}")
    assert all(torch.isfinite(tensor).all() for tensor in reference.values()), "premise: a finite reference"
    gradients = [name for name in reference if name != "output"]
    flex_error, eager_error = (sum(errors[label][name] for name in gradients) for label in ("flex", "eager"))
    assert flex_error <= eager_error, (
        f"flex gradients are further from fp64 than eager's: summed relative error {flex_error:.2e} against "
        f"{eager_error:.2e}"
    )


def _mini_operands(length, seed):
    generator = torch.Generator(device=DEV).manual_seed(seed)

    def draw(*shape, scale=1.0):
        return (torch.randn(*shape, device=DEV, generator=generator) * scale).to(torch.bfloat16)

    return {
        "q": draw(1, length, 24, 128),
        "k": draw(1, length, 8, 128),
        "v": draw(1, length, 8, 128),
        "features": draw(1, length, 24, 16, scale=0.5),
        "table": draw(16, 1024, scale=0.5),
        "sink": draw(1, length, 24),
    }


def _mini_call(x, bias, positions, window):
    attention = loop_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
        INKLING2_RELATIVE_FLEX, loop_modeling.eager_attention_forward
    )
    out, weights = attention(
        None,
        x["q"].transpose(1, 2),
        x["k"].transpose(1, 2),
        x["v"].transpose(1, 2),
        None,
        scaling=x["q"].shape[-1] ** -0.5,
        position_bias=bias,
        position_ids=positions,
        sliding_window=window,
        sinks=x["sink"].transpose(1, 2).unsqueeze(-1),
    )
    assert weights is None
    return out


def _skip_training_check():
    if detect_gpu_model() == "B300":
        return False
    log("Skipping the Inkling 2 training kernel check on this GPU.")
    return True


@contextmanager
def _training_settings(length):
    with (
        mock.patch.multiple(entry, PLAIN_FLOOR=length, PACKED_FLOOR=length, FULL_ROW_RANGES=(), SLIDING_ROW_RANGES=()),
        mock.patch.multiple(admission, stock_reasons=set(), served_routes=set()),
        mock.patch.dict(os.environ, HALO_INKLING2_FORCE_STOCK="0"),
    ):
        yield


def _mini_bias_producer(x):
    features = x["features"]
    hidden = features.flatten(2)
    config = loop_modeling.Inkling2LoopTextConfig(
        **(TINY_INKLING2_LOOP_TEXT | {"hidden_size": hidden.shape[-1], "d_rel": features.shape[-1]})
    )
    producer = loop_modeling.Inkling2LoopRelativePositionBias(
        config, features.shape[2], x["table"].shape[1], log_scaling=False
    ).to(device=hidden.device, dtype=hidden.dtype)
    with torch.no_grad():
        producer.linear.weight.copy_(torch.eye(hidden.shape[-1], device=hidden.device, dtype=hidden.dtype))
        producer.proj.copy_(x["table"])
    producer.emits_bias_inputs = True
    return producer, hidden


@torch.no_grad()
def check_training_wiring():
    """The patched Mini bias producer reaches the selected training kernel through the registered entry."""
    if _skip_training_check():
        return
    length = 1536
    x = _mini_operands(length, 0)
    producer, hidden = _mini_bias_producer(x)
    positions = torch.arange(length, device=DEV).unsqueeze(0)
    distance = loop_modeling.get_relative_distance(hidden, None, True)
    normalized = producer.norm(producer.linear(hidden).view_as(x["features"]), positions)
    product = (normalized @ producer.proj).transpose(1, 2)
    window = x["table"].shape[1]

    def check_served():
        with mock.patch.object(checkpoint, "_forward", wraps=checkpoint._forward) as forward:
            _mini_call(x, producer(hidden, distance, positions), positions, window)
            assert forward.call_count == 1, "The relative-bias producer did not reach the training kernel."

    with _training_settings(length):
        with (
            mock.patch.dict(os.environ, HALO_INKLING2_FORCE_STOCK="1"),
            mock.patch.object(checkpoint, "_forward", wraps=checkpoint._forward) as forward,
        ):
            forced = _mini_call(x, producer(hidden, distance, positions), positions, window)
            reference = _mini_call(x, product, positions, window)
            assert forward.call_count == 0
            assert torch.equal(forced.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8))
        with mock.patch.object(admission.logger, "handle", wraps=admission.logger.handle) as logged:
            check_served()
            assert any(
                "served sliding at length 1536, batch 1, layout plain, form one row." in call.args[0].getMessage()
                for call in logged.call_args_list
            )
        with mock.patch.object(producer, "forward", return_value=product):
            with TestCase().assertRaisesRegex(AssertionError, "did not reach the training kernel"):
                check_served()


def _mini_leaves(inputs, dtype=torch.bfloat16):
    return {name: value.detach().to(dtype=dtype, copy=True).requires_grad_() for name, value in inputs.items()}


def _mini_upstream(inputs, seed):
    query = inputs["q"]
    generator = torch.Generator(device=query.device).manual_seed(seed)
    return torch.randn(query.shape, device=query.device, generator=generator).to(torch.bfloat16)


@contextmanager
def _training_forward_visits():
    calls = []
    forward = checkpoint._forward

    def counted(*args, **kwargs):
        calls.append(kwargs["record"] if "record" in kwargs else args[-1])
        return forward(*args, **kwargs)

    with mock.patch.object(checkpoint, "_forward", counted):
        yield calls


def _served_mini_call(x, positions, window):
    with _training_forward_visits() as calls:
        out = _mini_call(x, entry.RelativeBiasInputs(x["features"], x["table"]), positions, window)
    recorded = torch.is_grad_enabled() and any(t.requires_grad for t in x.values())
    assert calls == [recorded], "The public call did not run the expected Inkling 2 training forward."
    return out


def _output_and_adjoints(out, leaves, upstream):
    gradients = torch.autograd.grad(out, tuple(leaves.values()), upstream.to(out.dtype))
    return {"output": out.detach(), **dict(zip(leaves, gradients, strict=True))}


def _mini_results(inputs, upstream, positions, arm):
    x = _mini_leaves(inputs, torch.float64 if arm == "eager" else torch.bfloat16)
    if arm == "kernel":
        out = _served_mini_call(x, positions, None)
    else:
        relative = (x["features"] @ x["table"]).transpose(1, 2)
        if arm == "eager":
            q, k, v = (x[name].transpose(1, 2) for name in ("q", "k", "v"))
            out = _eager_attention(q, k, v, relative, x["sink"].transpose(1, 2).unsqueeze(-1))
        else:
            out = _mini_call(x, relative, positions, None)
    return _output_and_adjoints(out, x, upstream)


def _check_quantity(name, result, stock, reference):
    energy = reference.square().sum().item()
    if energy == 0:
        assert not stock.count_nonzero() and not result.count_nonzero(), f"{name} must be zero on a zero reference."
        return

    def errors(value):
        error = value.double() - reference
        return (
            math.sqrt(error.square().sum().item() / energy),
            (error * reference).sum().item() / energy,
            error.abs().max().item(),
        )

    size, lean, worst = errors(result)
    stock_size, stock_lean, stock_worst = errors(stock)
    magnitude = reference.abs().max().item()
    spacing = math.ldexp(1.0, max(-133, math.frexp(magnitude)[1] - 8))
    assert size <= 3.87 * stock_size, f"{name} relative RMS error is {size}, with stock at {stock_size}."
    assert abs(lean - stock_lean) <= 0.0033, f"{name} lean is {lean}, with stock at {stock_lean}."
    assert worst <= 3.87 * stock_worst + spacing, f"{name} maximum error is {worst}, with stock at {stock_worst}."


def check_training_parity():
    """Compare the Mini output and each leaf adjoint with eager float64 at stock-calibrated limits."""
    if _skip_training_check():
        return
    length = 1536
    x = _mini_operands(length, 1)
    upstream = _mini_upstream(x, 2)
    positions = torch.arange(length, device=DEV).unsqueeze(0)
    with _training_settings(length), torch.enable_grad():
        reference = _mini_results(x, upstream, positions.clone(), "eager")
        stock = _mini_results(x, upstream, positions.clone(), "stock")
        result = _mini_results(x, upstream, positions.clone(), "kernel")
        for name, truth in reference.items():
            _check_quantity(name, result[name], stock[name], truth)


def check_training_forward_identity():
    """The detached forward and gradient recomputation return identical Mini output bytes."""
    if _skip_training_check():
        return
    length = 1536
    x = _mini_operands(length, 3)
    positions = torch.arange(length, device=DEV).unsqueeze(0)
    with _training_settings(length):
        with torch.no_grad():
            first = _served_mini_call(_mini_leaves(x), positions.clone(), None)
        with torch.enable_grad():
            again = _served_mini_call(_mini_leaves(x), positions.clone(), None)
        assert again.requires_grad, "The second call must record its backward."
        assert torch.equal(first.contiguous().view(torch.uint8), again.detach().contiguous().view(torch.uint8)), (
            "The two training forwards returned different output bytes."
        )


def _packed_positions(length):
    positions = torch.arange(length, device=DEV).unsqueeze(0)
    first, second = length // 5, 3 * length // 5
    positions[:, first:second] -= first
    positions[:, second:] -= second
    return positions


def _mini_checkpoint_trial(inputs, upstream, positions, stock, measure_memory=False):
    first = _mini_leaves(inputs)
    again = _mini_leaves(inputs)
    again["table"] = first["table"].detach().requires_grad_()
    positions = positions.clone()
    peaks = {}
    baseline = torch.cuda.memory_allocated()

    def visit(name, fn):
        if measure_memory:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        result = fn()
        if measure_memory:
            torch.cuda.synchronize()
            peaks[name] = torch.cuda.max_memory_allocated() - baseline
        return result

    def call(x):
        return _mini_call(x, entry.RelativeBiasInputs(x["features"], x["table"]), positions, None)

    with (
        mock.patch.dict(os.environ, HALO_INKLING2_FORCE_STOCK="1" if stock else "0"),
        _training_forward_visits() as calls,
    ):
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            detached = visit("forward", lambda: call(first))
        assert calls == ([] if stock else [False]), "The first forward ran an unexpected training route."
        del detached
        with torch.enable_grad():
            output = visit("recompute", lambda: call(again))
            assert calls == ([] if stock else [False, True]), "The recompute ran an unexpected training route."
            visit("backward", lambda: output.backward(upstream))
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
    return elapsed_ms, peaks


def check_training_time_and_memory():
    """The complete checkpointed Mini call is faster than stock and fits each stock pass."""
    if _skip_training_check():
        return
    length = 8192
    inputs = _mini_operands(length, 4)
    upstream = _mini_upstream(inputs, 5)
    positions = _packed_positions(length)
    times = {True: [], False: []}
    peaks = {}
    with _training_settings(length):
        for stock in (True, False):
            _mini_checkpoint_trial(inputs, upstream, positions, stock)
            samples = [
                _mini_checkpoint_trial(inputs, upstream, positions, stock, measure_memory=True)[1] for _ in range(3)
            ]
            peaks[stock] = {name: max(sample[name] for sample in samples) for name in samples[0]}
        for name, size in peaks[False].items():
            assert size <= peaks[True][name], (
                f"The training {name} peak is {size} bytes, with stock at {peaks[True][name]}."
            )
        for order in ((True, False), (False, True)) * 2:
            for stock in order:
                elapsed, _ = _mini_checkpoint_trial(inputs, upstream, positions, stock)
                times[stock].append(elapsed)
        kernel_ms, stock_ms = median(times[False]), median(times[True])
        log(
            f"The Mini checkpoint call took {kernel_ms:.3f} ms with the kernel and {stock_ms:.3f} ms with stock. "
            f"Pass peaks in bytes were {peaks[False]} for the kernel and {peaks[True]} for stock."
        )
        assert kernel_ms < stock_ms, f"The training call took {kernel_ms:.3f} ms, with stock at {stock_ms:.3f} ms."


def _logged_route(logged, fragment):
    return any(fragment in call.args[0].getMessage() for call in logged.call_args_list)


def _same_bytes(a, b):
    return torch.equal(a.detach().contiguous().view(torch.uint8), b.detach().contiguous().view(torch.uint8))


def check_training_refusals():
    """An unsafe operand or incoming gradient takes the stock computation for the same packed documents."""
    if _skip_training_check():
        return
    length = 1025
    inputs = _mini_operands(length, 6)
    positions = _packed_positions(length)
    window = inputs["table"].shape[-1]

    def stock(x):
        return _mini_call(x, (x["features"] @ x["table"]).transpose(1, 2), positions.clone(), window)

    with _training_settings(length):
        bad = inputs | {"table": inputs["table"].clone()}
        bad["table"][0, 0] = 8
        with torch.no_grad():
            expected = stock(bad)
            with (
                mock.patch.object(admission.logger, "handle", wraps=admission.logger.handle) as logged,
                _training_forward_visits() as calls,
            ):
                actual = _mini_call(
                    bad, entry.RelativeBiasInputs(bad["features"], bad["table"]), positions.clone(), window
                )
                assert not calls, "An out-of-range table reached the training forward."
                assert _logged_route(logged, f"used stock for sliding at length {length}, batch 1 (Values).")
                assert _same_bytes(actual, expected), "Operand refusal changed the stock output."
        with torch.enable_grad():
            upstream = _mini_upstream(inputs, 7)
            upstream.flatten()[0] = 2 * normalization_bound() ** 2
            baseline = _mini_leaves(inputs)
            reference = _output_and_adjoints(stock(baseline), baseline, upstream)
            leaves = _mini_leaves(inputs)
            with mock.patch.object(admission.logger, "handle", wraps=admission.logger.handle) as logged:
                output = _served_mini_call(leaves, positions.clone(), window)
                assert _logged_route(
                    logged, f"served sliding at length {length}, batch 1, layout packed, form one row."
                )
                result = _output_and_adjoints(output, leaves, upstream)
                assert _logged_route(
                    logged, f"used stock for sliding at length {length}, batch 1 (incoming gradient)."
                ), "The unsafe incoming gradient did not reach stock."
            for name in leaves:
                assert _same_bytes(result[name], reference[name]), (
                    f"Incoming-gradient refusal changed the stock {name} gradient."
                )


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_flex", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_eager", check_matches_eager)
    record_check(checks, "matches_eager_over_several_tiles", lambda: check_matches_eager(SEVERAL_TILES))
    record_check(checks, "packed_documents_stay_apart", check_packed_documents_stay_apart)
    record_check(checks, "mini_matches_eager", lambda: check_matches_eager(family="inkling2_loop_text"))
    record_check(
        checks, "mini_packed_documents_stay_apart", lambda: check_packed_documents_stay_apart("inkling2_loop_text")
    )
    record_check(checks, "speed_and_memory", check_speed_and_memory)
    record_check(checks, "bf16_against_fp64", check_bf16_against_fp64)
    record_check(checks, "training_wiring", check_training_wiring)
    record_check(checks, "training_parity", check_training_parity)
    record_check(checks, "training_forward_identity", check_training_forward_identity)
    record_check(checks, "training_time_and_memory", check_training_time_and_memory)
    record_check(checks, "training_refusals", check_training_refusals)
    return {"checks": checks}


if __name__ == "__main__":
    run()
