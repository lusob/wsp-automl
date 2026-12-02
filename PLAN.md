# Plan: WSP-AutoML (borrador para aprobación)

Un "AutoKeras" donde el LLM (Claude Opus 5.5) sustituye tanto a la búsqueda de arquitectura como al
optimizador: mira el dataset, elige un MLP pequeño y **escribe sus pesos en código como un circuito**.
Nada de descenso de gradiente, salvo el modo opcional de *warm start*.

---

## 1. Qué existe ya

| Trabajo | Qué escribe el LLM | Bucle | Datos / benchmark | Baselines | Resultado |
|---|---|---|---|---|---|
| **Garrido-Merchán, "Zero-Shot WSP … Structured Datasets"** (arXiv 2611.19292). Es el más parecido. | Los pesos de un modelo `linear` o `mlp8` (8 unidades ReLU), escritos como números literales | **Un solo disparo**: el LLM ve el train completo en el prompt (hasta 300 filas) y no ejecuta código ni evalúa antes de entregar. Cada entrega queda sellada con una predicción pre-registrada | 9 problemas sintéticos ("rungs": XOR, kink, spiral…), Iris, Wine, Breast Cancer y Concrete (regresión, 1.005 filas). **Una sola partición** por dataset | La misma red entrenada con Adam (20 semillas), OLS, regresión logística, LDA/QDA, kNN, RF y GBT | En Iris, Wine y Breast Cancer queda entre 0 y 0,7 puntos por debajo de GBT/RF. En Concrete, R² 0,744 frente a 0,875 de GBT. Falla en kink y spiral. Sin TabPFN, sin AutoML y sin warm start |
| **Hoo, …, Hutter, "Weights & Caches"** (arXiv 2611.20174) | (A) los 3,7M de pesos de nanoTabPFN **sin ver datos**; (B) parches en TabPFN-3.5 | Sesiones con Codex y sin gradientes. En (B) hay 3 consultas de feedback | TabArena (20 y 51 tareas) | nanoTabPFN preentrenado; TabPFN-3.5 de serie | (A) AUC 0,849 frente a 0,876 del modelo preentrenado; su punto débil son las interacciones entre variables |
| **Physics2Weight** (arXiv 2611.12954) | Pesos y arquitectura de redes que resuelven EDPs | Prompt con restricciones físicas, edición de arquitectura y refinamiento iterativo con feedback externo | 4 EDPs (calor, advección, Burgers, Allen-Cahn) | PINNs y WSP base | Error menor que las PINN, pero los residuos de la EDP no siempre bajan. No es tabular |
| **WSP original** (Takehi et al., MIT) | Políticas MinAtar, Go y ediciones en LLMs | De 0 a 50 forward passes; un cambio solo se queda si mejora | — | PPO | Es el patrón que ya reutilizamos en Model Booster |

> Aviso: las cifras de 2611.19292 y 2611.20174 a partir de la sección 4 salen de un resumen automático
> del artículo, no de una lectura literal. Las verificaré antes de citarlas en el README.

## 2. En qué nos diferenciamos

Cada punto es una pregunta que esos trabajos no responden:

1. **Agente con código y presupuesto de validación, frente a números literales en un disparo.** El LLM
   escribe un `build.py` que construye el circuito: umbrales sobre cuantiles, unidades AND/OR e
   interacciones explícitas. Puede analizar el train (estadísticas descriptivas, no ajuste) y dispone de
   `try.py` con N evaluaciones en validación. Cada evaluación devuelve métricas, matriz de confusión y los
   peores ejemplos. El harness se queda siempre con la mejor versión en validación. Hipótesis: así se
   arregla lo que fallaba en kink, spiral e interacciones.
2. **Régimen de pocos datos.** Su punto fuerte teórico es el conocimiento previo. Proponemos curvas de
   aprendizaje con n_train ∈ {16, 32, 64, 128, completo}, comparando WSP con LR, GBT, TabPFN y MLP.
   Ninguno de los dos trabajos lo mide.
3. **Conocimiento de dominio frente a memorización.** Ablación con descripción y nombres reales de
   columnas, frente a una versión anonimizada (`f1..fn`, clases permutadas). Iris o Breast Cancer pueden
   estar memorizados. Así medimos cuánto aporta la descripción y cuánto el recuerdo.
4. **Warm start.** Se comparan los pesos WSP + Adam con la misma red con inicialización aleatoria + Adam:
   pérdida de validación por época y accuracy con pocos datos. No está estudiado en ninguno de los dos.
5. **Baselines más duras y protocolo más limpio.** TabPFN (el estado del arte en tablas pequeñas) y un
   AutoML real (AutoGluon o FLAML; AutoKeras si la máquina lo permite), además de LR, XGBoost, RF y el MLP
   desde cero con la misma arquitectura. Usamos **5 particiones** con media ± desviación (no una sola) y
   reportamos coste en $ y tiempo por modelo.
6. **Producto, no solo experimento.** API de scikit-learn, `explain()` neurona a neurona, exportación a
   ONNX, sandbox y tope de coste.

Hipótesis honesta: en tablas medianas con todos los datos, GBT y TabPFN ganarán. Donde WSP puede competir
es con pocas filas y mucha semántica, y en interpretabilidad.

## 3. Diseño del paquete (Python ≥ 3.11)

```
wspml/                      (nombre provisional)
  estimators.py   WSPClassifier / WSPRegressor (fit(X, y, description=...), predict, predict_proba, score, explain, save/load)
  profile.py      perfil del dataset: tipos, estadísticas, cuantiles por clase, correlaciones, filas de ejemplo
  prep.py         preprocesado fijo y visible: z-score de numéricas y one-hot de categóricas (forma parte del modelo)
  net.py          MLP en numpy: forward, validación de formas, save/load .npz, to_torch(), to_onnx()
  brew.py         bucle: workspace temporal + brief + backend LLM + selección del mejor en validación
  brief.py        BRIEF.md: reglas (sin optimizadores, sin sklearn.fit, sin búsqueda aleatoria) y receta de circuitos
  templates/      lib.py (helpers: idx, umbral en unidades originales, AND/OR), build.py, try.py
  backends/       claude_cli.py (claude -p, entorno limpio, IDs únicos); sdk.py (Anthropic SDK, si hay API key)
  sandbox.py      ejecución en subproceso con timeout, sin red, cwd = workspace; el test nunca entra al workspace
  finetune.py     warm start con PyTorch (opcional, extra [torch])
bench/            run_bench.py, datasets.py (OpenML/sklearn), baselines.py, informe -> results/*.csv + tabla del README
tests/            net, prep, sandbox, estimators con un backend falso (sin coste)
```

- **Arquitectura**: el LLM elige profundidad (1–2 capas ocultas), anchura (≤ 64) y activación
  (ReLU/tanh), dentro de límites que valida el harness.
- **Reglas de pureza**: en el workspace está prohibido importar optimizadores, sklearn o scipy.optimize, y
  también resolver mínimos cuadrados. Se comprueba de forma estática y se avisa en el informe. Sí se
  permiten estadísticas descriptivas.
- **Particiones**: train (visible), val (solo a través de `try.py`, con presupuesto) y test (oculto en el
  proceso padre).
- **Coste**: `max_usd` y `max_tries` configurables. Se registran los tokens y el $ de cada modelo.
- **README**: aviso de que se envían muestras de datos al LLM.

## 4. Benchmark propuesto

- **Clasificación**: iris, wine, breast-cancer, pima-diabetes, blood-transfusion, credit-g, banknote.
- **Regresión**: concrete y diabetes (sklearn).
- **Núcleo**: 9 datasets × 2 particiones con WSP (las baselines con 5) ≈ 18 modelos WSP.
- **Extras**: curva de pocos datos (3 datasets × 4 tamaños = 12) y ablación anonimizada (3).
- Unos **~33 modelos WSP** en total; a $3–5 cada uno, entre **$100 y $165**. El núcleo solo cuesta ~$55–90.

## 5. Máquina potente

El código ligero (paquete, tests, sandbox) se puede desarrollar aquí. Las baselines pesadas (TabPFN,
AutoGluon/AutoKeras) y los ~33 brews conviene ejecutarlos en una máquina con ≥16 GB de RAM (GPU opcional
para TabPFN). Esa máquina necesita Python ≥ 3.11 y `claude` con sesión iniciada **o** `ANTHROPIC_API_KEY`.
Por eso conviene incluir los dos backends. Ahora mismo la app no tiene conexiones SSH guardadas y la nube
no está disponible para esta carpeta: la nube exigiría subir el repo a GitHub.

## 6. Decisiones abiertas

1. ¿Qué máquina? Una conexión SSH que añadas en la app, una VM en la nube, o que yo deje `make bench`
   listo y lo lances tú allí.
2. ¿Qué backend LLM? Recomendado: los dos (CLI por defecto, SDK si hay API key).
3. ¿Nombre del paquete? `wspml`, `wsp_automl` o `weightsmith`.
4. ¿Tope de gasto? Núcleo (~$55–90) o núcleo + extras (~$100–165).
5. ¿Alcance? Solo tabular (supuesto por defecto).
