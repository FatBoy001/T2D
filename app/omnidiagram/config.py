from dataclasses import dataclass

import torch

@dataclass
class OmniDiagramConfig:
    model_id: str = "Y36521478Y/omnidiagram_3B_rl"
    device: str = "xpu"
    dtype: torch.dtype = torch.bfloat16
    max_new_tokens: int = 1024
    attn_implementation: str = "sdpa"