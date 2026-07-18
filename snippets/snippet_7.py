# Bonus — cómo cambiar a FP4 (la alternativa que *no* elegimos) y por qué:
#
#   cfg = SLMConfig(quant_type="fp4")
#   ...
#
# Comparativa conceptual (medible con el código de arriba):
#
# ┌─────────┬─────────────┬────────────────────────┬──────────────────────────┐
# │ formato │ bytes/param │ distribución cuantiles │ idoneidad para pesos LLM │
# ├─────────┼─────────────┼────────────────────────┼──────────────────────────┤
# │ FP4 (E2M1) │ 0.50     │ uniforme              │ ❌ asume rango simétrico │
# │ INT4      │ 0.50      │ uniforme              │ ❌ ignora forma de los W │
# │ NF4 (Dettmers)│ 0.50  │ optimizada para N(0,1) │ ✅ pesos ≈ gaussianos    │
# └─────────┴─────────────┴────────────────────────┴──────────────────────────┘
#
# Resultado típico en Gemma 3 1B:
#   FP16 baseline  →  ~2.0 GB
#   NF4 cuantizado →  ~250 MB   (~8× compresión, ~3–5× throughput)
#   FP4 cuantizado →  ~250 MB   (mismo tamaño, peor perplexity en docs)
#
# Por eso el curso eligió NF4 y no "4 bits a secas".