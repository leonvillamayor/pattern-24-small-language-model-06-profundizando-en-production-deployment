"""
Episodio 6 · Pattern 24: Small Language Model
Etapa 2 del pipeline — Cuantización 32 → 4 bits con NF4

En el Episodio 5 dejamos el Gemma 3 1B destilado sirviéndose con vLLM/SGLang/Ollama
para absorber 10 devs en paralelo a 19 s/doc. Pero antes de servir hay que comprimir:
un FP32 de 1B parámetros pesa ~2 GB y no cabe en GPUs pequeñas. Aquí llega la
segunda etapa — bajar a 4 bits *después* de destilar, no antes.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Literal

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

# ---------------------------------------------------------------------------
# 1. Detección de hardware: el compute_dtype de NF4 depende del silicio
# ---------------------------------------------------------------------------

def pick_compute_dtype() -> torch.dtype:
    """Elige el dtype de cálculo que acompaña al peso NF4.

    - Ampere+ (A100, A10, 3090, 4090): bf16 → rango dinámico nativo.
    - Volta/Turing (V100, T4, 2080): fp16 → lo más cercano a bf16 sin soporte.
    - CPU / GPU muy antigua: fp32 — NF4 sigue funcionando, pero sin aceleración.
    """
    if not torch.cuda.is_available():
        return torch.float32
    cap = torch.cuda.get_device_capability()
    # sm_80 = Ampere; sm_90 = Hopper
    return torch.bfloat16 if cap[0] >= 8 else torch.float16


# ---------------------------------------------------------------------------
# 2. SLMConfig extendido (retoma la dataclass del episodio anterior sin
#    redefinirla; aquí añadimos knobs de cuantización)
# ---------------------------------------------------------------------------

@dataclass
class SLMConfig:
    """Configuración del SLM destilado. Hereda del ep. 5; añade cuantización."""

    # --- campos ya existentes en el curso (no redefinidos) ---
    model_id: str = "google/gemma-3-1b-it"          # proxy del checkpoint destilado
    attn_implementation: str = "eager"               # coherente con ep. 5
    max_new_tokens: int = 256
    few_shot_k: int = 3

    # --- novedad del episodio 6: cuantización 4-bit ---
    quant_4bit: bool = True
    quant_type: Literal["nf4", "fp4"] = "nf4"         # por qué nf4: lo vemos abajo
    use_double_quant: bool = True                    # nested quant sobre las constantes
    compute_dtype: torch.dtype = field(default_factory=pick_compute_dtype)


def build_bnb_config(cfg: SLMConfig) -> BitsAndBytesConfig:
    """Empaqueta los knobs de NF4 en el config que espera transformers."""
    if not cfg.quant_4bit:
        raise ValueError("Este episodio asume cuantización 4-bit; "
                         "desactívala solo para la comparativa FP16.")
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.quant_type,          # "nf4" vs "fp4"
        bnb_4bit_compute_dtype=cfg.compute_dtype,    # bf16/fp16 según GPU
        bnb_4bit_use_double_quant=cfg.use_double_quant,
    )


# ---------------------------------------------------------------------------
# 3. Carga del modelo destilado y aplicación de NF4
# ---------------------------------------------------------------------------

def load_student_4bit(cfg: SLMConfig) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Carga el estudiante de 1B y le aplica NF4 en caliente."""
    bnb_config = build_bnb_config(cfg)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        quantization_config=bnb_config,
        attn_implementation=cfg.attn_implementation,
        device_map="auto",                            # reparte GPU/CPU si hace falta
        torch_dtype=cfg.compute_dtype,                # dtype de los buffers no-cuánt
    )
    model.eval()
    return model, tokenizer


def load_baseline_fp16(cfg: SLMConfig) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Carga el mismo modelo en FP16 para comparar memoria y latencia."""
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        torch_dtype=torch.float16,
        attn_implementation=cfg.attn_implementation,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# 4. Métrica que importa: bytes por parámetro y latencia por documento
# ---------------------------------------------------------------------------

def report_footprint(label: str, model: AutoModelForCausalLM) -> float:
    """Imprime y devuelve el tamaño del modelo en MB (post-cuantización)."""
    bytes_total = model.get_memory_footprint()
    mb = bytes_total / (1024 ** 2)
    n_params = sum(p.numel() for p in model.parameters())
    bytes_per_param = bytes_total / max(n_params, 1)
    print(f"[{label}] {n_params/1e9:.2f}B params · "
          f"{mb:,.0f} MB · {bytes_per_param:.2f} bytes/param")
    return mb


def time_doc(model, tokenizer, prompt: str, max_new_tokens: int = 256) -> float:
    """Cronometra un forward + decode para emular 19 s/doc del ep. 5."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        _ = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# 5. Demo end-to-end: misma función, dos precisiones, comparación honesta
# ---------------------------------------------------------------------------

PROMPT = """Documenta esta función en estilo Google: