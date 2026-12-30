import torch
from peft import LoraConfig, PeftModel, get_peft_model


def attach_lora(module: torch.nn.Module, rank: int) -> PeftModel:
    return get_peft_model(module, LoraConfig(
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        r=rank,
        lora_alpha=rank,
        init_lora_weights=True,
    ))
