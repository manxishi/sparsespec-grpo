"""Fixed experiment settings.

Every arm (vLLM baseline, SparseSpec) imports these, so the two runs cannot
drift apart. Change a value here only with team agreement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

MODEL_ID = "Qwen/Qwen3-1.7B"
ENABLE_THINKING = True

TRAIN_DATASET = "EleutherAI/hendrycks_math"
TRAIN_LEVELS = ("Level 3", "Level 4", "Level 5")
MATH500_DATASET = "HuggingFaceH4/MATH-500"
AIME24_DATASET = "HuggingFaceH4/aime_2024"

PROMPT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."

MAX_PROMPT_TOKENS = 1024
MAX_RESPONSE_TOKENS = 16384
MAX_MODEL_LEN = 17408  # MAX_PROMPT_TOKENS + MAX_RESPONSE_TOKENS

PROMPTS_PER_STEP = 16
SAMPLES_PER_PROMPT = 8
ROLLOUTS_PER_STEP = PROMPTS_PER_STEP * SAMPLES_PER_PROMPT  # 128

# Rollout sampling: pure sampling. SparseSpec's rejection sampler must match.
ROLLOUT_TEMPERATURE = 1.0
ROLLOUT_TOP_P = 1.0
ROLLOUT_TOP_K = -1

# Eval sampling (Qwen3 thinking-mode recommendation).
EVAL_TEMPERATURE = 0.6
EVAL_TOP_P = 0.95
EVAL_TOP_K = 20

# "Tail" phase of a rollout: fewer than this fraction of sequences still active.
TAIL_ACTIVE_FRACTION = 0.25


@dataclass
class TrainConfig:
    steps: int = 100
    seed: int = 0
    lr: float = 1e-6
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    kl_beta: float = 0.0
    loss_agg: str = "token-mean"  # mean over all response tokens in the batch
    adv_eps: float = 1e-6
    logprob_chunk: int = 1024  # positions per lm_head/log_softmax chunk
    resume_every: int = 10
    export_steps: tuple[int, ...] = (0, 25, 50, 75, 100)
    max_tokens: int = MAX_RESPONSE_TOKENS
    prompts_per_step: int = PROMPTS_PER_STEP
    samples_per_prompt: int = SAMPLES_PER_PROMPT
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def fixed_settings() -> dict:
    """All Section 1 constants, for logging as W&B config."""
    return {k: v for k, v in globals().items() if k.isupper()}
