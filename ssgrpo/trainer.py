"""HF transformers GRPO trainer.

* fp32 master weights, forward/backward under autocast(bfloat16)
* never materializes full logits: log-probs come from lm_head + log_softmax over
  response positions in chunks of ``logprob_chunk`` positions, with each chunk
  checkpointed
* gradient checkpointing, micro-batch 1, sdpa attention
* loss = -sum_i A_i * sum_t logp_{i,t} / N_tok, where N_tok counts ALL response
  tokens in the batch (token-mean); on-policy, so the importance ratio is 1; beta = 0
* groups with all-equal rewards have A = 0: their backward is skipped, but
  they still get a no-grad forward so trainer NLL and entropy cover every sample (RQ4)
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from ssgrpo import config as C
from ssgrpo.config import TrainConfig


def group_advantages(rewards: list[float], group_size: int, eps: float = 1e-6) -> tuple[list[float], float]:
    """A = (r - mean_group) / (std_group + eps); all-equal groups get A = 0.

    Uses the sample (unbiased) std, as in TRL's GRPO. Returns (advantages,
    fraction of groups with all-equal rewards)."""
    t = torch.tensor(rewards, dtype=torch.float64).view(-1, group_size)
    mean = t.mean(dim=1, keepdim=True)
    std = t.std(dim=1, keepdim=True, unbiased=True)
    equal = (t.max(dim=1).values == t.min(dim=1).values)
    adv = (t - mean) / (std + eps)
    adv[equal] = 0.0
    return adv.view(-1).tolist(), equal.double().mean().item()


@dataclass
class SeqItem:
    prompt_ids: list[int]
    resp_ids: list[int]
    adv: float
    engine_logprobs: list[float] | None = None


class Trainer:
    def __init__(self, cfg: TrainConfig, model_id: str = C.MODEL_ID, attn: str = "sdpa"):
        from transformers import AutoModelForCausalLM

        self.cfg = cfg
        self.model_id = model_id
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, attn_implementation=attn).cuda()
        self.model.config.use_cache = False
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train()
        self.tied = bool(getattr(self.model.config, "tie_word_embeddings", False))
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            betas=tuple(cfg.betas),
            weight_decay=cfg.weight_decay,
            eps=1e-8,
            fused=True,
        )

    # ------------------------------------------------------------------ log-probs
    def _chunk_fn(self, h: torch.Tensor, tgt: torch.Tensor):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model.lm_head(h)
        logits = logits.float()
        logz = torch.logsumexp(logits, dim=-1)
        lp = logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - logz
        with torch.no_grad():
            p = torch.softmax(logits, dim=-1)
            ent = logz - (p * logits).sum(-1)
        return lp, ent

    def seq_logprobs(self, prompt_ids: list[int], resp_ids: list[int], grad: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token log-probs and entropies of resp_ids given prompt_ids."""
        P, R = len(prompt_ids), len(resp_ids)
        ids = torch.tensor(prompt_ids + resp_ids, device="cuda").unsqueeze(0)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = self.model.model(input_ids=ids).last_hidden_state[0]  # [L, H]
            h = h[P - 1 : P + R - 1]
            tgt = ids[0, P : P + R]
            lps, ents = [], []
            step = self.cfg.logprob_chunk
            for s in range(0, R, step):
                hc, tc = h[s : s + step], tgt[s : s + step]
                if grad:
                    lp, ent = checkpoint(self._chunk_fn, hc, tc, use_reentrant=False)
                else:
                    lp, ent = self._chunk_fn(hc, tc)
                lps.append(lp)
                ents.append(ent.detach())
            return torch.cat(lps), torch.cat(ents)

    # ------------------------------------------------------------------ one GRPO step
    def train_step(self, items: list[SeqItem], nll_all: bool = True) -> dict:
        n_tok = sum(len(x.resp_ids) for x in items)
        assert n_tok > 0
        self.opt.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        nll_sum = ent_sum = 0.0
        tok_scored = 0
        gap_sum, gap_n = 0.0, 0
        n_bwd = 0
        for x in items:
            if not x.resp_ids:
                continue
            need_grad = x.adv != 0.0
            if not need_grad and not nll_all:
                continue
            lp, ent = self.seq_logprobs(x.prompt_ids, x.resp_ids, grad=need_grad)
            if need_grad:
                loss = -(x.adv * lp.sum()) / n_tok
                loss.backward()
                n_bwd += 1
            lpd = lp.detach()
            nll_sum += -lpd.sum().item()
            ent_sum += ent.sum().item()
            tok_scored += len(x.resp_ids)
            if x.engine_logprobs is not None and len(x.engine_logprobs) == len(x.resp_ids):
                elp = torch.tensor(x.engine_logprobs, device=lpd.device)
                gap_sum += (elp - lpd).abs().sum().item()
                gap_n += len(x.resp_ids)
            del lp, ent
        torch.cuda.synchronize()
        t_fb = time.time() - t0

        t1 = time.time()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip).item()
        for g in self.opt.param_groups:
            g["lr"] = self.cfg.lr
        self.opt.step()
        torch.cuda.synchronize()
        t_opt = time.time() - t1
        return {
            "train/nll": nll_sum / max(tok_scored, 1),
            "train/entropy": ent_sum / max(tok_scored, 1),
            "train/grad_norm": grad_norm,
            "train/lr": self.cfg.lr,
            "train/n_backward_seqs": n_bwd,
            "train/resp_tokens": n_tok,
            "train/vllm_logprob_gap": gap_sum / gap_n if gap_n else float("nan"),
            "time/train_fwd_bwd_s": t_fb,
            "time/optimizer_s": t_opt,
            "train/tokens_per_s": tok_scored / t_fb if t_fb > 0 else 0.0,
            "mem/trainer_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
        }

    # ------------------------------------------------------------------ export / state
    def export_bf16(self, out_dir: str | Path, with_tokenizer: bool = True) -> float:
        """Write an HF-format bf16 checkpoint (model.safetensors + config [+ tokenizer])."""
        from huggingface_hub import snapshot_download
        from safetensors.torch import save_file

        t0 = time.time()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sd = {}
        for k, v in self.model.state_dict().items():
            if self.tied and k == "lm_head.weight":
                continue
            sd[k] = v.detach().to(torch.bfloat16).contiguous().cpu()
        tmp = out / "model.safetensors.tmp"
        save_file(sd, str(tmp), metadata={"format": "pt"})
        tmp.rename(out / "model.safetensors")
        src = Path(snapshot_download(self.model_id, allow_patterns=["*.json", "*.txt", "merges.txt"]))
        for f in src.iterdir():
            if f.name in ("model.safetensors.index.json",):
                continue
            if f.suffix in (".json", ".txt") and (with_tokenizer or f.name in ("config.json", "generation_config.json")):
                shutil.copy(f, out / f.name)
        return time.time() - t0

    def state_dict(self) -> dict:
        return {"model": self.model.state_dict(), "opt": self.opt.state_dict()}

    def load_state_dict(self, sd: dict) -> None:
        self.model.load_state_dict(sd["model"])
        self.opt.load_state_dict(sd["opt"])


def write_json(path: str | Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=str))

