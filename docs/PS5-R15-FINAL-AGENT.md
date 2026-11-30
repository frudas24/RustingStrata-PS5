# ORDEN UNIFICADA — R15-Final / PS5 Linux / RustingStrata

## Misión
Eres el agente ejecutor sobre la PS5 real. R15-A/B y cuatro auditorías están implementadas. Congela el código y ejecuta una campaña causal reproducible, no una optimización nueva. Queremos (1) conocer qué geometrías permiten residencia FULL real con contexto asignado 65536, (2) aislar FULL rápido frente a MAILBOX completamente residente y PARTIAL, (3) verificar paridad y repetibilidad FP32, (4) medir R12 IQINT64 frente a IQ base solo con residencia estrictamente igual. La divergencia R14 a 64K (1026 expertos no residentes, 4 predicciones distintas) es una observación, no causalidad demostrada. No iniciar R15-C, R16, Venus ni microkernels nuevos.

## 0. Identidad, aplicación y entorno
- El único parent de este delta es `d9ca0a0cdc2aaee19264511070fb827701951ca1`. Verifica el SHA-256 del bundle con el manifiesto adjunto, `git status --porcelain`, `git rev-parse HEAD`, `git bundle verify /ruta/RustingStrata-PS5-R15-Final.bundle`, `git fetch /ruta/RustingStrata-PS5-R15-Final.bundle refs/heads/ps5/r15-final`, `git merge --ff-only FETCH_HEAD`, `git diff --check`, `git fsck --no-dangling`. Si ya estás en el HEAD del bundle, no lo reapliques. Si HEAD difiere, no hagas reset, rebase, merge con conflictos ni cherry-pick: reporta el estado. No alteres fuentes ni scripts para hacer pasar gates.
- Trabaja sobre el HEAD final, sin cambios de código. Lee PS5-R15.md, PS5-R15-AUDIT.md, PS5-R15-LAUNCH.md, PS5-R15-FINAL.md. No reutilices evidencias de versiones anteriores como si fueran de este HEAD. Define `MODEL_MOE` (GGUF real del Qwen MoE utilizado en R14, primer shard si hay varios), `MODEL_DENSE` (GGUF denso ya utilizado), `DEEP_CORPUS` (mismo corpus fijo de R14). Verifica existencia, tamaños y SHA-256 de todos los shards y corpus. No sustituyas modelos ni datos sin declararlo; si falta un input, ejecuta únicamente gates que no dependan de él y reporta BLOCKED.
- Crea una raíz nueva de resultados, sin sobrescribir datos: `OUT=$(realpath -m "results/r15-final-$(date -u +%Y%m%dT%H%M%SZ)"); mkdir -p "$(dirname "$OUT")"; mkdir "$OUT"`. `export PYTHONDONTWRITEBYTECODE=1`. Usa bash con pipefail; captura código de salida de cada comando (incluido el de cargo a través de tee). Nunca ocultes errores con `|| true`. Conserva logs también de intentos fallidos.
- Captura HEAD, git status, uname, Vulkan summary, Rust/Cargo/glslc, configuración CPU/afinidad/governor, RAM/swap, versión de RADV/Mesa, `dmesg` pertinente si es accesible y hashes del binario/modelos/corpus. No cambies firmware, driver, swap, límites de RAM, GPU/CPU clock, kernel ni heap budgets para conseguir PASS. No hagas profiling simultáneo que contamine tiempos. Una sola campaña a la vez. Conserva la configuración R14; fat LTO, `znver2`, 6 threads, chunk 512, KV Q8, MTP 0, sin R4 ni R13 LUT. No usar PGO distinto. No heredar variables STRATA_/PS5_ no controladas; inspecciona las que necesite el toolchain. Usa el toolchain original o reporta explícitamente diferencias.

## 1. Gates previos obligatorios (sin promoción)
Ejecuta desde el repo. Cada script tiene sus propios markers y comprobaciones; captura stdout/stderr y exit code en OUT. No confundas pruebas sintéticas con GPU real.

```bash
PS5_R2_BUILD=1 PS5_LTO=fat bash tools/ps5/build.sh
python3 tools/ps5/check-r15.py
bash tools/ps5/test-r14-audit.sh --offline
bash tools/ps5/test-r14-audit.sh --cpu
bash tools/ps5/test-r13-audit.sh --offline
bash tools/ps5/test-r13-audit.sh --cpu
source tools/ps5/env.sh
cargo test --locked --release --target "$PS5_TARGET" --features ps5-r2 --lib expert_cache::tests:: -- --test-threads=1
cargo test --locked --release --target "$PS5_TARGET" --features ps5-r2 --lib r15_route_tests:: -- --test-threads=1
bash tools/ps5/test-r13-audit.sh --gpu "$OUT/inherited-gpu"
bash tools/ps5/test-r14-audit.sh --context "$MODEL_MOE" "$OUT/context.log"
bash tools/ps5/test-r14-audit.sh --kv-growth "$MODEL_DENSE" "$OUT/kv-growth.log"
bash tools/ps5/test-r14-dense.sh "$OUT/dense"
```

Registra el hash del binario **después** del build y comprueba que no cambia hasta el final. Si usas un CARGO_TARGET_DIR distinto, pasa `--bin "$BIN"` a todas las campañas; define `BIN="$CARGO_TARGET_DIR/$PS5_TARGET/release/rustingstrata"` después de source. Los scripts heredados deben usar los mismos settings. Un fallo real en cualquier gate bloquea promoción y se investiga; no continuar a diagnósticos dependientes si el sustrato no es confiable. Un modelo faltante debe quedar explícito. No uses resultados de cargo check como prueba de ejecución Rust.

## 2. Capacidad de residencia a 64K (FULL, pp512)
Prueba 2048, 1024, 512 MiB por separado, sin reutilizar directorios ni procesos. Conserva incluso los fallos, no abortes todos los candidatos por un presupuesto insuficiente de uno; sí detén campaña ante device loss, error de retirada o corrupción. Para cada cap usa el binario verificado.

```bash
python3 tools/ps5/r15-causal.py --bin "$BIN" --model "$MODEL_MOE" --corpus "$DEEP_CORPUS" --ctx 65536 --pp 512 --tg 32 --reps 2 --threads 6 --chunk 512 --iq-tile 0 --full-only --pool-mb 2048 --out "$OUT/cap2048"
```

Repite exactamente con `--pool-mb 1024` y `512` y nombres cap1024/cap512. Si es posible, repite cada carga en proceso nuevo (nombres `capXXXX-repeatN`), registra todos los intentos; dos reps dentro de un proceso no acreditan estabilidad de asignación entre procesos. Compara planes, presupuesto, heap shortfall, número de pools, slot bytes, residentes, SHA lógico, presión RAM/swap y tiempos. No confundir heap shortfall de un tipo de memoria con fallo definitivo; el driver puede encontrar otra opción. Carga de pp512 a ctx65536 es un probe de capacidad, no calidad profunda. No elijas automáticamente el cap más pequeño o rápido.

## 3. Paridad de geometrías (8K, FULL)
Si FULL2048 puede cargar a 8K, compara cada candidato 1024/512 que corresponda con FULL2048 / FULL candidato / FULL2048, topología igual, geometría distinta, todos los logits idénticos. No sustituir referencia 2048 si falla; documentar INCONCLUSIVE. Si un candidato no cambia geometría efectiva, no declarar paridad entre geometrías distintas.

```bash
python3 tools/ps5/r15-causal.py --bin "$BIN" --model "$MODEL_MOE" --corpus "$DEEP_CORPUS" --ctx 8192 --pp 512 --tg 32 --reps 2 --threads 6 --chunk 512 --iq-tile 0 --allocation-only --pool-mb 512 --out "$OUT/parity512"
```

Repite para 1024. Registra `cross_geometry_validated`, repetibilidad de FULL, topología y hashes. Selecciona explícitamente un CAP con evidencia de capacidad 64K y paridad a 8K para la fase siguiente (2048 es la referencia si pasa capacidad; no requiere compararse consigo mismo). Si no hay cap acreditado, detén la campaña dependiente y reporta.

## 4. Diagnóstico causal FULL / MAILBOX / PARTIAL / FULL
Determina `PARTIAL_MB` a partir de `r15_alloc_plan.full_bytes` de la topología real y el presupuesto disponible: entero positivo MiB inferior al total, suficiente para que existan residentes y misses, compatible con las guardas. 9036 MiB solo fue ilustrativo; no hardcodear ni garantizar 9214 residentes. Justifica el valor, mantén el mismo presupuesto en las comparaciones cuando sea viable; si cambias presupuesto o corpus, nueva serie identificada, no mezclar. Requiere staging prefill y misses decode realmente ejercitados.

```bash
python3 tools/ps5/r15-causal.py --bin "$BIN" --model "$MODEL_MOE" --corpus "$DEEP_CORPUS" --ctx 8192 --pp 512 --tg 32 --reps 2 --threads 6 --chunk 512 --iq-tile 0 --pool-mb "$CAP" --partial-mb "$PARTIAL_MB" --out "$OUT/causal8k"
python3 tools/ps5/r15-causal.py --bin "$BIN" --model "$MODEL_MOE" --corpus "$DEEP_CORPUS" --ctx 65536 --pp 65024 --tg 32 --reps 2 --threads 6 --chunk 512 --iq-tile 0 --pool-mb "$CAP" --partial-mb "$PARTIAL_MB" --out "$OUT/causal64k"
```

Ejecuta 64K solo tras 8K válido y capacidad acreditada. La salida `validated:true` certifica el contrato experimental, **no** paridad automática entre regímenes. `scored:false`, `production_promotion:false` deben permanecer. En cada brazo verifica topología y top-k reales, placement start/end, hits+misses = decode_tokens × capas MoE × top-k, prefill_pairs exactos, mailbox_reads exactos en brazos no rápidos, `swaps=0`, `cpu_prefill_experts=0`, CPU pairs=misses, staging y misses positivos en PARTIAL. FULL/MAILBOX deben tener misma colocación; FULL y MAILBOX sin misses ni CPU work; FULL sin mailbox. FULL final y repeticiones internas deben ser bitwise idénticas. Si `worker_resumes` aparece en PARTIAL, consérvalo y analiza, no lo ocultes. REQ/DONE inválidos, NaN/Inf, duplicados, slot incorrecto o logs faltantes = fallo de validez; no interpretar diferencias numéricas. `different_bits` cuenta palabras FP32 distintas, no bits individuales. Reporta primera fila divergente (step 0 es post-prefill), max abs, argmax por rep y paso, hashes y contadores. No medir ROI con esta campaña.

Interpretación: FULL vs MAILBOX divergente apunta a la costura de ruta mailbox sin cambio de placement, no demuestra bug CPU; FULL vs MAILBOX idénticos y PARTIAL divergente acotan a staging/CPU/mezcla/placement, no prueban cuál; si primer desvío es step 0 examina prefill antes de atribuirlo a decode. Si controles FULL divergen, campaña inválida. Si PARTIAL no ejercita ambos caminos, INCONCLUSIVE y nueva carga fija representativa; no cambiar controles silenciosamente.

## 5. R12 bajo residencia estricta (no mezclar R14 histórico)
Solo si capacidad y controles FULL son confiables y no hay fallo de infraestructura sin resolver. Si PARTIAL diverge pero la campaña es válida, no promover PARTIAL; se puede evaluar FULL separadamente, dejando la causa pendiente. Primero ctx65536/pp65024 y luego 8K y 32K con pp acordes a profundidad (por ejemplo 7680 y 32256, documentados); mismo CAP acreditado y flags por profundidad. A/B/B/A IQ base 0 frente a IQ64, tile dense 0, R11 IQ32 on, R13 LUT off, R4 off. No cambiar optimizaciones entre fases. No utilizar un nuevo candidato sin autorización.

```bash
common=(--bin "$BIN" --model "$MODEL_MOE" --tile 0 --base-iq-tile 0 --iq-tile 64 --require-full-residency --r15-pool-mb "$CAP" --ctx 65536 --pp 65024 --tg 32 --reps 2 --threads 6 --chunk 512 --corpus "$DEEP_CORPUS")
python3 tools/ps5/r14-campaign.py "${common[@]}" --mode bench --out "$OUT/r12-64k-bench"
# Solo si summary.json dice validated:true, incluso si accepted:false por NO_ROI:
python3 tools/ps5/r14-campaign.py "${common[@]}" --mode quality --bench-reference "$OUT/r12-64k-bench" --out "$OUT/r12-64k-quality"
python3 tools/ps5/r14-campaign.py "${common[@]}" --mode natural --out "$OUT/r12-64k-natural"
```

El CLI bench puede retornar 1 por NO_ROI aun con validated:true; inspecciona summary y distingue del fallo. No ejecutes quality con benchmark no validado o sin manifiesto de este HEAD. Requiere `greedy_cross_validated:true`, raw FP32 bitwise por repetición y entre brazos, misma residencia, topología, inputs, dispatch y binario. Repetir con ctx8192/pp7680 y ctx32768/pp32256 en directorios propios si los recursos permiten; cada profundidad debe tener su propio bench-reference. ROI aplica únicamente a bench, según gate existente (score y ambos pares >=1.03, worst>=0.95, estabilidad); reporta prefill/decode por workload, no solo promedio. Natural tiene su propia validación de generación, no cuenta como throughput fixed. No recomendar promoción hasta revisión humana de evidencia completa.

## 6. Integridad, paradas y entrega
- Verifica `artifact_sha256` de cada summary validado: para cada nombre, SHA-256 del archivo en el mismo directorio debe coincidir. No reescribas el manifiesto para 'arreglar' un fallo; conserva todo. Comprueba hashes modelo/bin/corpus al cierre. El manifiesto no es firma; añade SHA-256 de todos los artefactos al paquete final. Incluye también logs sin summary o rechazados. No eliminar FP32 para reducir tamaño; usa archivo comprimido o volúmenes con hashes independientes. Registra código de salida, duración y comandos completos por fase.
- Detén ese proceso y no continúes pruebas dependientes ante `Vulkan buffer retirement failed;`, device lost, hang/timeout, RAM guard, corrupción, NaN, evidencia inválida o cambio de identidad. Preserva evidencia, no confundir timeout/error de driver con capacidad no disponible. No reiniciar sistema ni alterar configuración sin autorización. Una capacidad no disponible con error tipado puede ser INCONCLUSIVE del candidato, no prueba de bug ni permiso para relajar guardas.
- Crea `REPORT-R15-FINAL.md` y tabla CSV/JSON de todos los intentos: fase, ctx/pp/tg/reps, cap, residencia total/residente, hit/miss/staging/CPU pairs/resumes, estado, exit code, tiempos, presión memoria, hash y rutas. Para cada comparación incluye first_different_step, palabras FP32, max_abs, argmax y conclusión limitada a la evidencia. Incluye inventario de gates PASS/FAIL/INCONCLUSIVE/BLOCKED/NOT_RUN, razón y próximos experimentos recomendados. Diferencia resultados reales de inferencias. No inventar mediciones.
- Empaqueta árbol de resultados, reporte, inventario, logs, identidad, hashes, scripts de ejecución si creaste alguno fuera del repo, dumps íntegros y `git status` final. Si el archivo es grande, dividir en volúmenes e incluir SHA256SUMS y comando de extracción. Entrega el reporte y paquete al investigador. No tocar código productivo ni enviar commits de optimización en esta misión. Si hay bug nuevo, localiza archivo/línea/hipótesis y evidencia mínima reproducible; propone delta aparte, no lo apliques por cuenta propia.

Criterio de éxito de la misión: evidencia honesta y reproducible, incluidas las fronteras que fallen, y ausencia de cambios no autorizados. No se exige que todos los candidatos carguen o que la hipótesis original sea cierta. El objetivo es aprender qué ocurre realmente en la PS5.
