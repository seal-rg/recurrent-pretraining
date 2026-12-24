import pytest
import torch

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("importing recpre registers Triton kernels, which needs a GPU", allow_module_level=True)

from recpre.raven_config_minimal import RavenConfig
from recpre.raven_modeling_minimal import (
    CosineExitEvaluator,
    HuginnDynamicCache,
    NumStepsGenerator,
    RavenForCausalLM,
)


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = RavenConfig(
        n_embd=64,
        n_heads=4,
        vocab_size=128,
        padding_multiple=128,
        intermediate_size=128,
        block_size=64,
        mean_recurrence=4,
    )
    return RavenForCausalLM(config).eval()


@pytest.fixture
def dropped_tokens(monkeypatch):
    """Collect every cache lookup that returns fewer tokens than the sequence has."""
    dropped = []
    update = HuginnDynamicCache.update

    def checked_update(self, key_states, value_states, step_idx_tensor, lookup_strategy=None):
        keys, values = update(self, key_states, value_states, step_idx_tensor, lookup_strategy)
        if keys.shape[-2] != self._seen_tokens:
            dropped.append((int(step_idx_tensor), self._seen_tokens - keys.shape[-2]))
        return keys, values

    monkeypatch.setattr(HuginnDynamicCache, "update", checked_update)
    return dropped


def test_forward_attends_to_tokens_that_exited_early(model, dropped_tokens):
    evaluator = NumStepsGenerator(lambda pos: 1 if pos == 0 else 4)
    out = model.forward_with_adaptive_compute(torch.arange(6)[None], evaluator)
    assert out.stats["compute_steps"] == [1, 4, 4, 4, 4, 4]
    assert dropped_tokens == []


def test_generate_attends_to_tokens_that_exited_early(model, dropped_tokens):
    evaluator = NumStepsGenerator(lambda pos: 4 if pos % 2 == 0 else 1)
    model.generate_with_adaptive_compute(torch.arange(6)[None], max_length=12, exit_evaluator=evaluator)
    assert dropped_tokens == []


@pytest.mark.parametrize("n_prelude, block", [(2, 4), (1, 4), (1, 2), (2, 6)])
def test_latest_m4_reuses_the_same_layer_for_any_layout(n_prelude, block):
    cache = HuginnDynamicCache("latest-m4", n_prelude, block)

    def update(step, value):
        state = torch.full((1, 1, 1, 1), float(value))
        return cache.update(state, state, torch.tensor(step))[0].flatten().tolist()

    for step in range(n_prelude + block):  # the first token exits after one iteration
        update(step, step)
    for step in range(n_prelude + 2 * block):  # the second token runs two
        keys = update(step, 100 + step)
        if step >= n_prelude + block:
            assert keys == [step - block, 100 + step]


def test_generate_with_static_cache(model):
    evaluator = NumStepsGenerator(lambda pos: 4)
    out = model.bfloat16().generate_with_adaptive_compute(
        torch.arange(6)[None], max_length=12, exit_evaluator=evaluator, cache_implementation="static"
    )
    assert out.shape == (1, 12)


def test_cosine_exit_resolves_default_threshold_in_bf16():
    torch.manual_seed(0)
    previous = torch.nn.functional.normalize(torch.randn(1, 1, 5280), dim=-1) * 76.4
    noise = torch.nn.functional.normalize(torch.randn(1, 1, 5280), dim=-1) * 76.4
    latents = previous + 0.0167 * noise  # 1 - cos = 1.4e-4

    evaluator = CosineExitEvaluator()
    evaluator.init(previous.bfloat16())
    exits, _, exit_values = evaluator.check(None, latents.bfloat16(), {})  # type: ignore
    assert exit_values.item() == pytest.approx(1.4e-4, rel=0.1)
    assert exits.all()
