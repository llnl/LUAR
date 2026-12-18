"""LUAR-CRUD inference using the fork's original Transformers version."""
import json

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast

from src.models.layers import SelfAttention

from .download import REVISION, WEIGHTS


class Encoder(nn.Module):
    version = f"LUAR-CRUD:{REVISION}:510:episode-v1"

    def __init__(self, device="cuda"):
        super().__init__()
        config = json.loads((WEIGHTS / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = RobertaTokenizerFast(
            vocab_file=str(WEIGHTS / "vocab.json"), merges_file=str(WEIGHTS / "merges.txt")
        )
        backbone = RobertaConfig(**config["backbone_config"])
        self.transformer = RobertaModel(backbone)
        self.attention = SelfAttention()
        self.linear = nn.Linear(backbone.hidden_size, config["embedding_size"])
        state = load_file(str(WEIGHTS / "model.safetensors"))
        # Transformers 4.14 persists this deterministic buffer, newer exports omit it.
        state["transformer.embeddings.position_ids"] = self.transformer.embeddings.position_ids
        self.load_state_dict(state, strict=True)
        self.to(device).requires_grad_(False).eval()

    @torch.inference_mode()
    def encode(self, text):
        """One work = one episode. Batch the backbone without cutting off the story."""
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if not tokens:
            raise ValueError("Empty work")
        chunks = [self.tokenizer.build_inputs_with_special_tokens(tokens[i:i+510])
                  for i in range(0, len(tokens), 510)]
        pooled = []
        for i in range(0, len(chunks), 16):
            batch = self.tokenizer.pad({"input_ids": chunks[i:i+16]}, return_tensors="pt")
            batch = batch.to(self.linear.weight.device)
            hidden = self.transformer(**batch, output_hidden_states=False).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            pooled.append((hidden * mask).sum(1) / mask.sum(1))
        episode = torch.cat(pooled).unsqueeze(0)
        attended = self.attention(episode, episode, episode)
        return self.linear(attended.amax(dim=1))[0].cpu().numpy()


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Check the NVIDIA driver and CUDA_VISIBLE_DEVICES.")
    encoder = Encoder()
    vector = encoder.encode("Even before the morning train arrived, the town was awake.")
    norm = torch.from_numpy(vector).norm()
    if vector.shape != (512,) or not torch.isfinite(norm) or norm <= 0:
        raise SystemExit("LUAR did not return a valid 512-dimensional vector.")
    print(torch.cuda.get_device_name(), encoder.linear.weight.device, vector.shape, "norm", norm.item(),
          "PyTorch", torch.__version__, "CUDA", torch.version.cuda)
