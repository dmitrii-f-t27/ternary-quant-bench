# LinkedIn Post Drafts (English & Russian)

> All metrics below are verified measurements from `results/benchmark_results.json` on an **Apple M4 (16 GB Unified Memory, macOS 27.2.1)** running **`llama.cpp` `b8500` (`342d6125b`)** across the iso-architecture **1.67B** pair **`tiiuae/Falcon3-1B-Instruct`** and **`tiiuae/Falcon3-1B-Instruct-1.58bit`** (`1,669,408,768` parameters, `131,072` vocab).

---

## Option 1 — English Version

Most 1.58-bit / ternary LLM benchmarks online fall into one of two traps:
1. "Fake-quantizing" `{-1, 0, +1}` weights inside FP16 PyTorch matmuls (still moving 16 bits/weight across memory, so ternary looks slower than FP16).
2. Comparing a ternary model from one lab against a dense model with a completely different architecture, parameter count, and tokenizer—making raw perplexity comparisons meaningless.

I built an open, single-command benchmark (`ternary-quant-bench`) to test real packed GGUF kernels (`llama.cpp` `b8500`) on an Apple M4 (16 GB RAM) using an exact iso-architecture, iso-tokenizer 1.67B pair: `tiiuae/Falcon3-1B-Instruct` vs. `tiiuae/Falcon3-1B-Instruct-1.58bit`.

Measured results on 4 Apple M4 Performance cores (`-ngl 0`, `--no-mmap`, 5 reps, isolated `/usr/bin/time -l` RSS, 40 WikiText-2 chunks = 20,480 tokens):

• **F16 (16.00 bpw):** 3,188.8 MiB disk | 2,909.0 MiB RSS | 22.9 tok/s decode (34.2 tok/s on Metal GPU) | PPL 9.62
• **Q8_0 (8.50 bpw):** 1,696.3 MiB disk | 2,159.2 MiB RSS | 47.1 tok/s decode (59.7 tok/s on Metal GPU) | PPL 9.64
• **Q4_K_M (5.04 eff. bpw):** 1,008.1 MiB disk | 1,409.3 MiB RSS | 57.5 tok/s decode (92.4 tok/s on Metal GPU) | PPL 9.83
• **Native 1.58-bit QAT — `TQ2_0` (2.06 body / 3.18 eff. bpw):** 637.2 MiB disk | 1,118.0 MiB RSS | **89.2 tok/s decode** | PPL 14.54
• **Native 1.58-bit QAT — `TQ1_0` (1.69 body / 2.93 eff. bpw):** 586.6 MiB disk | 1,067.3 MiB RSS | **72.9 tok/s decode** | PPL 14.54
• **Naive Ternary PTQ Ablation (`PTQ-TQ2_0`):** 637.2 MiB disk | 101.6 tok/s decode | **PPL 1,767,044.5** (complete collapse)

Four concrete engineering takeaways:

1. **CPU ternary outruns GPU FP16 & INT8 on decode:** Because single-stream decode on Apple Silicon is memory-bandwidth bound (~120 GB/s Unified Memory), `QAT-TQ2_0` on 4 CPU cores (**89.2 tok/s**) beats 10-core Metal GPU `F16` (34.2 tok/s) by **2.61×** and Metal GPU `Q8_0` (59.7 tok/s) by **1.49×**, leaving the GPU free.
2. **Bit-alignment beats maximal bit-packing:** `TQ2_0` (4 trits/byte, 2-bit shifts) decodes **22% faster** than `TQ1_0` (5 trits/byte, base-3 unpacking: `3^5 = 243`) at the exact same 14.5435 perplexity, for just +50.6 MiB on disk.
3. **1.58-bit is a training regime, never a PTQ flag:** Applying `TQ2_0` directly to dense `F16` weights (`PTQ-TQ2_0`) explodes perplexity from 9.62 to 1.77M. Quantization-Aware Training is non-negotiable.
4. **Honest trade-offs at sub-2B scale:** Untied 131K-vocab embeddings + LM head make up 32.2% of parameters (raising effective bpw from 2.06 to 3.18), and `Q4_K_M` still holds a clear perplexity advantage (9.83 vs. 14.54) plus mature Metal GPU shaders (92.4 tok/s).

Full code, raw JSON, executed notebook, charts, and pytest validation suite: https://github.com/dmitrii-f-t27/ternary-quant-bench

#MachineLearning #LLM #Quantization #AppleSilicon #InferenceOptimization #SystemsEngineering #LlamaCpp

---

## Option 2 — Русская версия (Russian Version)

Большинство публичных бенчмарков 1.58-битных (тернарных) LLM попадают в одну из двух ловушек:
1. «Фейковая» квантизация весов `{-1, 0, +1}` внутри `torch.float16` (по шине памяти всё равно гоняются 16 бит на вес плюс накладные расходы на маскирование — в итоге тернарная модель кажется медленнее FP16).
2. Сравнение тернарной модели одной архитектуры со стандартной моделью другого размера и с другим токенизатором, где прямое сравнение perplexity теряет физический смысл.

Собрал воспроизводимый открытый бенчмарк (`ternary-quant-bench`) на реальных упакованных GGUF-ядрах (`llama.cpp` `b8500`) на **Apple M4 (16 ГБ Unified Memory)**. Чтобы убрать конфаундеры архитектуры и словаря, взял строго изоморфную пару на **1.67B параметров** (одинаковая геометрия `18L`, `d=2048`, `131,072` токена): `tiiuae/Falcon3-1B-Instruct` и официальную QAT-модель `tiiuae/Falcon3-1B-Instruct-1.58bit`.

Реальные замеры на 4 производительных P-ядрах Apple M4 (`-ngl 0`, `--no-mmap`, 5 повторов, изолированный Peak RSS через `/usr/bin/time -l`, 40 чанков WikiText-2 = 20 480 токенов):

• **F16 (16.00 bpw):** 3188.8 MiB диск | 2909.0 MiB RSS | 22.9 tok/s decode (34.2 tok/s на Metal GPU) | PPL 9.62
• **Q8_0 (8.50 bpw):** 1696.3 MiB диск | 2159.2 MiB RSS | 47.1 tok/s decode (59.7 tok/s на Metal GPU) | PPL 9.64
• **Q4_K_M (5.04 eff. bpw):** 1008.1 MiB диск | 1409.3 MiB RSS | 57.5 tok/s decode (92.4 tok/s на Metal GPU) | PPL 9.83
• **Native 1.58-bit QAT — `TQ2_0` (2.06 body / 3.18 eff. bpw):** 637.2 MiB диск | 1118.0 MiB RSS | **89.2 tok/s decode** | PPL 14.54
• **Native 1.58-bit QAT — `TQ1_0` (1.69 body / 2.93 eff. bpw):** 586.6 MiB диск | 1067.3 MiB RSS | **72.9 tok/s decode** | PPL 14.54
• **Наивный тернарный PTQ (`PTQ-TQ2_0`, абляция без QAT):** 637.2 MiB диск | 101.6 tok/s decode | **PPL 1,767,044.5** (полная деградация)

Четыре инженерных вывода без хайпа:

1. **Тернарный decode на CPU обгоняет FP16 и INT8 на Metal GPU:** авторегрессионная генерация при `batch=1` упирается в пропускную способность памяти (~120 ГБ/с у M4). Упакованный `QAT-TQ2_0` только на 4 ядрах CPU (**89.2 tok/s**) работает в **2.61× быстрее** Metal GPU `F16` (34.2 tok/s) и в **1.49× быстрее** Metal GPU `Q8_0` (59.7 tok/s), оставляя GPU полностью свободным.
2. **Выравнивание под SIMD важнее предельной упаковки:** `TQ2_0` (4 трита на байт, побитовые сдвиги) даёт **+22% к скорости decode** относительно `TQ1_0` (5 тритов на байт по основанию 3: `3^5 = 243`) при абсолютно идентичной perplexity (`14.5435`) и разнице на диске всего 50.6 MiB.
3. **1.58-bit — это режим обучения (QAT), а не флаг post-training квантизации:** прямая квантизация плотных FP16-весов в `TQ2_0` (`PTQ-TQ2_0`) взрывает PPL с 9.62 до 1.77 млн. Без QAT тернарные веса не работают.
4. **Честные компромиссы на масштабе <2B:** несвязанные `embed_tokens` + `lm_head` со словарём 131K занимают 32.2% всех параметров модели (поднимая эффективный bpw с 2.06 до 3.18), а 4-битный `Q4_K_M` пока заметно выигрывает по качеству (PPL 9.83 против 14.54) и имеет готовые шейдеры под Metal GPU (92.4 tok/s).

Репозиторий со скриптами воспроизведения, сырым JSON, выполненным Jupyter-ноутбуком, графиками и `pytest`-тестами: https://github.com/dmitrii-f-t27/ternary-quant-bench

#LLM #Quantization #AppleSilicon #LlamaCpp #MLSystems #Inference #EdgeAI
