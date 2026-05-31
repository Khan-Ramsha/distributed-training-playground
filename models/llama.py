
"""RoPE(Rotary Position Encoding)"""
import torch
import torch.nn as nn
import math
from dataclasses import dataclass

""" Base class: every model inherits base class"""
from abc import ABC, abstractmethod

class BaseModel(ABC, nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self._build_model()

    @abstractmethod
    def _build_model(self):
        """"Initializes layers, embeddings."""
        pass
    
    @abstractmethod
    def decoder_layer(self, layer_idx) -> nn.Module:
        """ Model specific decoder layer implementation"""
        pass

    @abstractmethod
    def norm_layer(self, hidden_size, eps) -> nn.Module:
        """Normalization Layer for model"""
        pass
    
    @abstractmethod
    def rotary_embedding(self, dim, rope_theta) -> nn.Module:
        """" Positional Encoding"""
        pass

    @abstractmethod
    def forward(self, input_ids, attention_mask = None):
        pass

@dataclass
class Config:
    model_name: str = ""
    model_type: str = ""
    hidden_size: int =  1536 #dim per token
    hidden_act: str = "silu"
    intermediate_size : int  = 8960
    num_attention_heads : int = 12
    num_hidden_layers : int = 28
    num_key_value_heads : int = 2
    vocab_size : int = 151936
    max_position_embeddings : int = 32768 # max seq len
    tie_word_embeddings : bool = True
    rms_norm_eps: int = 1e-06
    rope_theta: float = 1000000.0
    rope_scaling: dict = None

    _available_models = []

    @classmethod
    def config_from_model(cls, name: str, **kwargs):
        for cfg in cls._available_models:
            if cfg["model_name"] == name:
                config_dict = cfg.copy()
                config_dict.update(kwargs) # custom parameters
                return cls(**config_dict)
        raise ValueError(f"Unknown Model: {name}")
    @classmethod
    def from_dict(cls, config_dict):
        return cls(**config_dict)
   
llama_variants = [
    dict(
        model_name = "Llama-3.2-1B",
        model_type= "llama",
        hidden_size =  2048, 
        hidden_act = "silu",
        intermediate_size = 8192,
        num_attention_heads = 32,
        num_hidden_layers = 16,
        num_key_value_heads = 8,
        vocab_size = 128256,
        max_position_embeddings = 131072, # max seq len
        tie_word_embeddings = True,
        rms_norm_eps = 1e-05,
        rope_theta = 500000.0, 
        rope_scaling = {
            "factor": 32.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3"
        }

    )   
]

Config._available_models.extend(llama_variants)

def _compute_llama3_inv_freq(
    dim: int,
    base: float,
    factor: float,
    low_freq_factor: float,
    high_freq_factor: float,
    old_context_len: int,
) -> torch.Tensor:
    """Llama-3 RoPE scaling applied to the standard inv_freq."""
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))

    low_freq_wavelen  = old_context_len / low_freq_factor   # e.g. 8192 / 1 = 8192
    high_freq_wavelen = old_context_len / high_freq_factor  # e.g. 8192 / 4 = 2048

    wavelen = 2 * math.pi / inv_freq

    inv_freq_scaled = torch.where(
        wavelen > low_freq_wavelen,
        inv_freq / factor,
        inv_freq,
    )

    smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
        high_freq_factor - low_freq_factor
    )
    smoothed = (1 - smooth_factor) * inv_freq_scaled / factor + smooth_factor * inv_freq_scaled

    is_medium = ~(wavelen < high_freq_wavelen) & ~(wavelen > low_freq_wavelen)
    inv_freq_scaled = torch.where(is_medium, smoothed, inv_freq_scaled)

    return inv_freq_scaled

class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, rope_theta: float, rope_scaling: dict | None = None):
        """
        rope_scaling: None for vanilla RoPE. For Llama-3.2 pass:
            {
                "rope_type": "llama3",
                "factor": 32.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            }
        """
        super().__init__()
        self.dim = dim
        self.rope_theta = rope_theta

        if rope_scaling is None or rope_scaling.get("rope_type", "default") == "default":
            inv_freq = 1.0 / (rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        elif rope_scaling["rope_type"] == "llama3":
            inv_freq = _compute_llama3_inv_freq(
                dim=dim,
                base=rope_theta,
                factor=rope_scaling["factor"],
                low_freq_factor=rope_scaling["low_freq_factor"],
                high_freq_factor=rope_scaling["high_freq_factor"],
                old_context_len=rope_scaling["original_max_position_embeddings"],
            )
        else:
            raise NotImplementedError(f"rope_type={rope_scaling['rope_type']!r} not supported")

        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, position_ids=None):
        B = x.shape[0]
        T = x.shape[-2]
        if position_ids is None:
            position_ids = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)

        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(B, -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = "cpu" if x.device.type == "mps" else x.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = emb.cos(), emb.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
    
"""rotating key values"""
def rotate_half(x):
    #split into first and second half
    x1 = x[..., : x.shape[-1] // 2] 
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim = -1)

def apply_rotary_emb(q, k, cos, sin):
    cos = cos.unsqueeze(1) #shape: [batch_size, :, seq_len, head_dim] making compatible to q & v shape
    sin = sin.unsqueeze(1)
    q_emb = (q * cos) + (rotate_half(q) * sin)
    k_emb = (k * cos) + (rotate_half(k) * sin)
    return q_emb, k_emb

"""
RMSNorm
formula: ai' = ai/RMS(a) * gi 
         RMS(a) = sqrt(1/n summation of ai^2)
         (g is a trainable/learnable vector)
"""
class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps #prevents division by zero
        self.weight = nn.Parameter(torch.ones(hidden_size)) # 'g' learnable vector using Parameter from torch - enable gradient computation during backward pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_type = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        norm_x = x * torch.rsqrt(variance + self.eps)
        return self.weight * norm_x.to(x_type)
    
"""SwiGLU (activation function) in Gated MLP"""

class MLP(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.silu = nn.SiLU()

    def forward(self, x):   
        x = self.down_proj(self.silu(self.gate_proj(x)) * self.up_proj(x))
        return x   

class LlamaGroupQueryAttention(nn.Module): #Llama Attention
    def __init__(self, dim, num_head_q, num_head_kv, layer_idx = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.dim = dim
        self.num_head_q = num_head_q
        self.num_head_kv = num_head_kv
        self.headD = dim // num_head_q
        assert self.headD * self.num_head_q == self.dim
        self.q_proj = nn.Linear(dim, self.headD * self.num_head_q, bias = False)
        self.k_proj = nn.Linear(dim, self.headD * self.num_head_kv, bias=False)
        self.v_proj = nn.Linear(dim, self.headD * self.num_head_kv, bias=False)
        self.o_proj = nn.Linear(self.headD * self.num_head_q, dim, bias=False)

    def forward(self, x, position_emb,  attention_mask):
        B, T, D = x.shape
        q = self.q_proj(x) #linear transformation, x@Wq + b (Wq learnable weight for query)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # q, k, v each of [B, T, D] but since multiple heads D is to be split num_head_q * head_dim
        #reshape  => [B, T, H, Hd] & transpose [B,T,H, Hd] => [B, H, T, Hd]
        q = q.view(B, -1, self.num_head_q, self.headD).transpose(1,2)
        k = k.view(B, -1, self.num_head_kv, self.headD).transpose(1,2)
        v = v.view(B, -1, self.num_head_kv, self.headD).transpose(1,2)
        
        #rotate key, query
        cos, sin = position_emb
        q, k= apply_rotary_emb(q, k, cos, sin)

       
        # repeating kv heads to match query head
        k = k.repeat_interleave(self.num_head_q // self.num_head_kv, dim = 1)
        v = v.repeat_interleave(self.num_head_q // self.num_head_kv, dim = 1)
        
        # context = F.scaled_dot_product_attention(
        #     q, k, v,
        #     attn_mask=None,
        #     dropout_p = 0.0,
        #     is_causal=True   # handles causal masking internally
        # )
        attn_scores = (q @ k.transpose(2, 3)) / (self.headD ** 0.5) # (b, n_heads, q_len, k_len)
        attn_scores = attn_scores.masked_fill(attention_mask, float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=-1)
        context = (attn_weights @ v).transpose(1, 2).reshape(B, T, self.headD * self.num_head_q)
        return self.o_proj(context)
    
class LlamaDecoderBlock(nn.Module):
    def __init__(self, config: Config, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = LlamaGroupQueryAttention(config.hidden_size, config.num_attention_heads, config.num_key_value_heads, config.rope_theta, layer_idx = layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config)
    
    def forward(self, x, pos_emb, attention_mask):
        residuals = x
        x = self.input_layernorm(x)
        x = self.attn(x, pos_emb, attention_mask)
        x = residuals + x
        residuals = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)
        x = residuals + x
        return x

class LlamaModel(BaseModel):
    def _build_model(self):
        self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size) 
        self.layers = nn.ModuleList(
            [self.decoder_layer(self.config, layer_idx) for layer_idx in range(self.config.num_hidden_layers)]
        )
        self.norm = self.norm_layer(self.config.hidden_size, self.config.rms_norm_eps)
        self.rotary = self.rotary_embedding(self.config.hidden_size // self.config.num_attention_heads, self.config.rope_theta)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)        
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight #tie embeddings
    
    def rotary_embedding(self, dim, base):
        return RotaryEmbedding(dim, base, rope_scaling=self.config.rope_scaling)
    
    def norm_layer(self, hidden_size, eps):
        return RMSNorm(hidden_size, eps)

    def decoder_layer(self, config, layer_idx):
        return LlamaDecoderBlock(config, layer_idx)
    
    def forward(self, input_ids, attn_mask = None,labels = None):
        B, T = input_ids.shape
        input_embeds = self.embed_tokens(input_ids) 
        position_ids = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, -1)
        hidden_states = input_embeds
        pos_emb = self.rotary(hidden_states, position_ids)
        
        num_tokens = hidden_states.shape[1]
        causal_mask = torch.triu(torch.ones(num_tokens, num_tokens, device=hidden_states.device, dtype=torch.bool), diagonal=1)
        if attn_mask is not None:
            padding_mask = (attn_mask == 0) #HIDE for value zero 
            combined_mask = causal_mask[None, None, :, :] | padding_mask[:, None, None, :]
        else:
            combined_mask = causal_mask[None, None, :, :] #broadcasting
        # passing hidden states to stack of blocks
        for layer in self.layers:
            hidden_states = layer(hidden_states, pos_emb, combined_mask)
        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            try:
                shift_logits = logits[..., :-1, :].contiguous()
            except Exception as e:
                raise e
            
            try:
                shift_labels = labels[..., 1:].contiguous()
            except Exception as e:
                raise e
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
        return {
            'loss': loss,
            'logits': logits
        }