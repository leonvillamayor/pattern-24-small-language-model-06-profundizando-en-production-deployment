from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                          # baja de 32/16 a 4 bits
    bnb_4bit_quant_type="nf4",                  # rejilla optimizada para N(0,1)
    bnb_4bit_compute_dtype=torch.float16,       # cálculo intermedio en FP16
    bnb_4bit_use_double_quant=True,             # cuantiza también las constantes
)

student_q = AutoModelForCausalLM.from_pretrained(
    "ruta/al/estudiante-1b-destilado",
    quantization_config=bnb_config,
    device_map="auto",
)