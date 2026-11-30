"""Settings shared by data preparation, experiments, and reporting."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
import hashlib
import json


@dataclass
class ExperimentConfig:
    mode: str = "full"
    seed: int = 42
    architectures: list[str] = field(default_factory=lambda: ["decoder_only", "encoder_decoder"])
    depths: list[int] = field(default_factory=lambda: [2, 4, 6])
    embedding_dim: int = 256
    num_heads: int = 8
    hidden_dim: int = 1024
    dropout: float = 0.1
    max_source_tokens: int = 256
    max_answer_tokens: int = 32
    max_new_tokens: int = 32
    batch_size: int = 16
    eval_batch_size: int = 8
    epochs: int = 15
    patience: int = 3
    learning_rate: float = 0.0003
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    llm_model: str = "Qwen/Qwen3-1.7B"
    llm_revision: str | None = None
    llm_max_input_tokens: int = 4096
    llm_max_new_tokens: int = 96
    agent_max_new_tokens: int = 512
    pipeline_size: int = 100
    trace_examples: int = 5
    train_limit: int | None = None
    val_limit: int | None = None
    test_limit: int | None = None

    def validate(self):
        if self.mode not in {"full", "smoke"}:
            raise ValueError("mode must be full or smoke")
        if set(self.architectures) - {"decoder_only", "encoder_decoder"}:
            raise ValueError("Unknown architecture")
        if not self.architectures or not self.depths or any(d < 1 for d in self.depths):
            raise ValueError("At least one architecture and a positive depth are required")
        if self.embedding_dim != 256 or self.num_heads != 8:
            raise ValueError("The assignment fixes embedding_dim=256 and num_heads=8")
        for name in ("batch_size", "eval_batch_size", "epochs", "patience", "max_new_tokens"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.max_source_tokens < 8 or self.max_answer_tokens < 2:
            raise ValueError("Token budgets are too short")
        if self.pipeline_size != 100 or self.trace_examples < 5:
            raise ValueError("The assignment requires a frozen 100-question subset and five traces")
        if self.mode == "full":
            if not {2, 4, 6}.issubset(self.depths):
                raise ValueError("A full assignment run must include depths 2, 4, and 6; use --smoke for a short check")
            if any(value is not None for value in (self.train_limit, self.val_limit, self.test_limit)):
                raise ValueError("A full assignment run uses all official split records; use --smoke for limited data")

    def smoke(self):
        self.mode = "smoke"
        self.depths = [2]
        self.epochs = 1
        self.train_limit = 64
        self.val_limit = 16
        self.test_limit = 5
        self.batch_size = 8
        self.eval_batch_size = 5
        self.max_source_tokens = 128
        self.max_answer_tokens = 24
        self.max_new_tokens = 24
        self.llm_max_new_tokens = 48
        return self

    def to_dict(self):
        return asdict(self)

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]


def load_config(path: Path, smoke: bool = False) -> ExperimentConfig:
    values = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    unknown = set(values) - set(ExperimentConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown config settings: {sorted(unknown)}")
    cfg = ExperimentConfig(**values)
    if smoke or cfg.mode == "smoke":
        cfg.smoke()
    cfg.validate()
    return cfg
