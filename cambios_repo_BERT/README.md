# Análisis temático de proyectos H2020

El proyecto estudia la clasificación de proyectos de investigación de Horizonte 2020 a partir de sus resúmenes. La taxonomía EuroSciVoc aporta la categoría objetivo de segundo nivel y la categoría de primer nivel de la misma rama. Se selecciona el primer código del proyecto que permite recuperar una categoría válida de segundo nivel.

Se comparan tres representaciones del texto (TF-IDF, Word2Vec y embeddings contextuales de BERT) y cuatro familias de modelos: regresión logística, SVM lineal, una red neuronal en PyTorch y BERT con fine-tuning. Después se analiza dónde y por qué fallan. Este README es el informe del proyecto. Las cifras y figuras proceden de los cuadernos de `notebooks/`, y las tablas completas están en `results/`.

## Reproducción

Con un entorno virtual activo, instala las dependencias de `requirements.txt` y abre los cuadernos con ese intérprete de Python. Coloca los extractos `projects.xlsx` y `SciVocCodes.xlsx` en `data/`. Los cuadernos se pueden ejecutar desde la raíz del repositorio o desde `notebooks/`, y comparten las utilidades de [`src/comun.py`](src/comun.py): rutas, carga de datos, partición, métricas y bootstrap.

1. [Diagnóstico de los datos](notebooks/01_EDA_Preparacion.ipynb) comprueba el esquema, los valores ausentes, los duplicados y la jerarquía.
2. [Etiquetado EuroSciVoc](notebooks/02_Etiquetado.ipynb) construye el dataset supervisado, audita las exclusiones y exporta los resultados a `data/processed/`.
3. [EDA del texto, baseline y partición](notebooks/03_EDA_Texto_Particion.ipynb) completa el análisis exploratorio y fija la partición en `results/particion.csv`.
4. [TF-IDF y Word2Vec](notebooks/04_Representaciones_TFIDF_W2V.ipynb) preprocesa el texto con spaCy y construye las dos representaciones.
5. [Embeddings contextuales](notebooks/05_Embeddings_Contextuales_Colab.ipynb) *(Colab, GPU)* extrae embeddings de BERT congelado.
6. [Modelos de scikit-learn](notebooks/06_Modelos_ScikitLearn.ipynb) entrena regresión logística y SVM lineal.
7. [Red neuronal en PyTorch](notebooks/07_Red_Neuronal_PyTorch.ipynb) entrena un MLP.
8. [Fine-tuning](notebooks/08_FineTuning_Colab.ipynb) *(Colab, GPU)* ajusta BERT a la tarea.
9. [Evaluación comparativa](notebooks/09_Evaluacion.ipynb) reúne todas las predicciones, calcula los intervalos de confianza y analiza los errores.
10. [Extensión: ¿qué aporta el texto?](notebooks/10_Extension_Metadatos.ipynb) compara metadatos, texto y su combinación.

Los cuadernos 05 y 08 clonan el repositorio en Colab y piden subir `data/processed/dataset_labeled.jsonl.gz`. Al terminar descargan sus salidas, que se copian a `data/processed/representaciones/` (embeddings) y a `results/predicciones/` (predicciones del fine-tuning). Después se vuelven a ejecutar los cuadernos 06, 07 y 09. Los Excel de entrada y `data/processed/` se conservan solo en local. Las predicciones, las tablas de resultados y las figuras sí se versionan.

Los datos de proyectos proceden de CORDIS. Los cuadernos trabajan con el extracto facilitado para el proyecto, en formato Excel. [Datos de proyectos Horizonte 2020 en CORDIS](https://data.europa.eu/data/datasets/cordish2020projects)

---

## 1. Problema y datos

El extracto contiene 35.378 proyectos con 19 columnas. La entrada del clasificador es el resumen (`summary`) y la salida es la categoría EuroSciVoc de segundo nivel. Cada proyecto puede tener varios términos EuroSciVoc. Siguiendo la sección 3 del enunciado, para cada proyecto se toma el primer término que permite recuperar un ancestro válido de nivel 2. Su raíz es la etiqueta de control de nivel 1.

El cuaderno 02 aplica esa regla, valida la jerarquía y audita las exclusiones:

| | Proyectos | % |
|---|---:|---:|
| Originales | 35.378 | 100,00 |
| Sin códigos EuroSciVoc | 3.326 | 9,40 |
| Con códigos pero sin nivel 2 válido (solo raíces) | 70 | 0,20 |
| **Conjunto supervisado** | **31.982** | **90,40** |

La cobertura del 90,40 % difiere en 0,09 puntos del 90,31 % de referencia del enunciado. Si solo se admitiera el código de la primera posición, la cobertura sería exactamente del 90,31 %. La diferencia la explican 31 proyectos cuyo primer código es una raíz, para los que se continúa con el siguiente código, como indica la regla escrita.

El 67,8 % de los proyectos tiene términos en más de una categoría de nivel 2. Si se eligiera por mayoría en lugar del primer término, cambiaría la etiqueta del 12,1 % de los proyectos en nivel 2 y del 11,5 % en nivel 1, en línea con el 12 % que cita el enunciado. Los 19 grupos de resúmenes idénticos se identifican con un *hash* para mantenerlos juntos en la partición.

## 2. Análisis exploratorio

![Distribución de clases](figures/03_distribucion_clases.png)

- **Desbalance.** Quedan 39 clases efectivas de nivel 2 y 6 de nivel 1. La clase más frecuente de nivel 2, *biological sciences*, tiene 3.464 proyectos (10,8 %) y la menos frecuente, *other medical sciences*, 9: una razón de 385 a 1. Siete clases tienen menos de 100 proyectos. En nivel 1, el desbalance es de 19 a 1.
- **Baseline.** Predecir siempre la clase mayoritaria da una exactitud de 0,108 en nivel 2 y de 0,391 en nivel 1, con un F1 macro de 0,005 y 0,094. Esa es la cota que todo modelo debe superar.
- **Longitud.** Los resúmenes son muy homogéneos: una mediana de 276 palabras y un corte cerca de 300, probablemente un límite del formulario. Hay 64 resúmenes con menos de 50 palabras, algunos sin contenido real («H2020»).

![Longitud de los resúmenes](figures/03_longitud_resumenes.png)

- **Año y país.** Los proyectos empiezan entre 2014 y 2022, unos 4.500 por año entre 2015 y 2019. Cinco países (UK, ES, DE, FR, IT) coordinan el 57 % de los proyectos, con perfiles temáticos parecidos.

![Año y país](figures/03_anio_pais.png)

- **Vocabulario.** Los términos más frecuentes (*project*, *new*, *research*) son palabras vacías del dominio: *project* aparece en el 61 % de los resúmenes. Los términos distintivos de cada área son claramente temáticos (*higgs*, *melanoma*, *manuscripts*, *forestry*). Sin embargo, en *economics and business* destacan *cosme*, *kam*, *eimc* y *een*, siglas de instrumentos de apoyo a pymes. Esos proyectos comparten una plantilla de resumen casi idéntica.

![Nube de palabras](figures/03_nube_palabras.png)

## 3. Protocolo experimental

- **Partición fija 70/15/15** (22.378 / 4.801 / 4.803 proyectos), estratificada por la clase de nivel 2, con semilla 2026. Los resúmenes idénticos se asignan siempre a la misma partición. Las 39 clases aparecen en las tres particiones. La partición está en [`results/particion.csv`](results/particion.csv) y todos los cuadernos la leen de ahí.
- **Validación para decidir y prueba para informar.** Todo lo que se aprende de los datos se ajusta solo con entrenamiento: vocabulario, IDF, Word2Vec, escaladores y modelos. Los hiperparámetros, el rango de n-gramas, la época de parada y la mejor configuración global se eligen por F1 macro en validación. La prueba se predice una vez por modelo.
- **Métricas.** La principal es el **F1 macro**, que da el mismo peso a las 39 clases. Se informa también de la exactitud y del F1 ponderado, más sensibles a las clases grandes, y del desglose por clase del mejor modelo.
- **Incertidumbre.** Los intervalos de confianza del 95 % se calculan con *bootstrap* (1.000 réplicas) sobre la partición de prueba. Las comparaciones entre modelos se hacen con *bootstrap* emparejado (sección 6).

## 4. Representaciones

**Preprocesamiento** ([cuaderno 04](notebooks/04_Representaciones_TFIDF_W2V.ipynb)). Se usa spaCy `en_core_web_sm` con los pasos siguientes:

1. Tokenización.
2. Conversión a minúsculas.
3. Eliminación de puntuación, números, tokens de menos de 3 letras y palabras vacías.
4. **Lematización.** Se prefiere al *stemming* porque los términos se pueden leer en el análisis de errores.

La mediana pasa de 276 palabras a 163 lemas por resumen.

| Representación | Decisiones | Dimensión |
|---|---|---|
| **TF-IDF** | `min_df=5` y `max_df=0,5`, que elimina las palabras vacías del dominio; tf sublineal; normalización ℓ2. Los unigramas más bigramas mejoran el F1 macro de validación en 4,4 puntos frente a solo unigramas, con un clasificador lineal fijo, así que se eligen | 111.253 (0,15 % no nulos) |
| **Word2Vec** | Entrenado con este corpus (solo entrenamiento) porque el vocabulario es muy técnico. Skip-gram de 300 dimensiones, ventana 8, `min_count=5` y 10 épocas. Cada documento es la media de los vectores de sus lemas. Las palabras fuera de vocabulario se ignoran (2,6 % de los tokens en entrenamiento, 3,5 % en validación y prueba). Los documentos sin palabras conocidas reciben el vector nulo (1 caso) | 300 |
| **BERT congelado** | `bert-base-uncased` sobre el texto original. Media de la última capa ponderada por la máscara de atención (no `[CLS]`, que sin fine-tuning no resume bien el documento). Los resúmenes de más de 510 tokens se dividen en ventanas de 510 con un solapamiento de 64 y se promedian. Medido con el tokenizador real, la mediana es de 364 tokens y solo 28 de 31.982 resúmenes superan los 510 ([`results/longitud_tokens_bert.csv`](results/longitud_tokens_bert.csv)) | 768 |

Los vecinos de Word2Vec confirman que capta la semántica del dominio. Por ejemplo, *photovoltaic* → *solar*, *multijunction*, *opv*, y *manuscript* → *testament*, *antiquarian*, *sermon*, *genizah*.

![Proyección de las representaciones](figures/04_proyeccion_representaciones.png)

## 5. Modelos

| Modelo | Hiperparámetros explorados (validación) | Elegidos en nivel 2 |
|---|---|---|
| Regresión logística multinomial ([06](notebooks/06_Modelos_ScikitLearn.ipynb)) | `C` ∈ {0,1, 1, 10, 100} × `class_weight` ∈ {ninguno, balanced} | TF-IDF: C=1, balanced · W2V: C=0,1, ninguno · BERT: C=0,1, balanced |
| SVM lineal ([06](notebooks/06_Modelos_ScikitLearn.ipynb)) | `C` ∈ {0,01, 0,1, 1} × `class_weight` | TF-IDF: C=0,1, balanced · W2V: C=0,1, ninguno · BERT: C=0,01, balanced |
| MLP en PyTorch ([07](notebooks/07_Red_Neuronal_PyTorch.ipynb)) | *dropout* ∈ {0,2, 0,5} × ponderación de la pérdida; época por parada temprana (paciencia 5) | TF-IDF: 0,5, balanceada, época 4 · W2V: 0,5, ninguna, época 13 · BERT: 0,5, balanceada, época 20 |
| Fine-tuning de BERT ([08](notebooks/08_FineTuning_Colab.ipynb)) | lr 2·10⁻⁵ con calentamiento del 10 %, lote 16, 512 tokens, pérdida sin ponderar; época (de 1 a 4) por F1 macro en validación | Nivel 2: época 4 (F1 macro val 0,401) · Nivel 1: época 3 (0,687) |

El MLP tiene una capa oculta de 512 unidades (Linear → ReLU → Dropout → Linear) y se entrena con AdamW. Con TF-IDF, la primera capa se implementa con `nn.EmbeddingBag` ponderado por los valores TF-IDF y `SparseAdam`, que es equivalente a una capa lineal sobre la matriz dispersa. Así solo se actualizan los pesos de los términos presentes en cada lote, y cada época tarda segundos en CPU frente a más de un minuto con la capa densa.

El fine-tuning parte del mismo `bert-base-uncased` que la representación congelada y añade una capa lineal de clasificación sobre `[CLS]`. A diferencia del cuaderno 05, aquí se actualizan todos los pesos del Transformer con las etiquetas. Se ejecutó en una GPU T4 de Google Colab. No se buscaron hiperparámetros por el coste de cada entrenamiento (unos 30 minutos por nivel): se usan los valores estándar de BERT y solo se elige la época en validación. El historial de entrenamiento está en [`results/finetuning_historial.csv`](results/finetuning_historial.csv).

![Curvas de validación](figures/06_curvas_validacion.png)

![Curvas de aprendizaje del MLP](figures/07_curvas_aprendizaje.png)

Las curvas de aprendizaje muestran un sobreajuste rápido con TF-IDF: la pérdida de validación toca su mínimo hacia la época 4 y después sube, mientras la de entrenamiento sigue bajando. La red tiene 57 millones de parámetros para 22.000 ejemplos. Con las representaciones densas (Word2Vec y BERT congelado), mucho más pequeñas, la parada llega más tarde.

En el fine-tuning de nivel 2, el F1 macro de validación sigue subiendo en la última época (0,272 → 0,357 → 0,376 → 0,401), así que con más épocas probablemente mejoraría algo. En nivel 1 alcanza su máximo en la época 3.

## 6. Resultados

### 6.1. Nivel 2 (39 clases)

| Modelo | F1 macro val | Exactitud test | **F1 macro test** | IC 95 % F1 macro | F1 ponderado test |
|---|---:|---:|---:|:---:|---:|
| **Fine-tuning BERT** | **0,401** | **0,595** | 0,388 | [0,371, 0,411] | **0,586** |
| SVM lineal · TF-IDF | 0,396 | 0,508 | **0,397** | [0,377, 0,415] | 0,517 |
| Reg. logística · TF-IDF | 0,388 | 0,487 | 0,374 | [0,357, 0,395] | 0,494 |
| MLP · TF-IDF | 0,376 | 0,525 | 0,379 | [0,353, 0,400] | 0,523 |
| MLP · Word2Vec | 0,333 | 0,484 | 0,309 | [0,292, 0,329] | 0,474 |
| SVM lineal · Word2Vec | 0,314 | 0,477 | 0,300 | [0,283, 0,316] | 0,467 |
| MLP · BERT congelado | 0,311 | 0,407 | 0,298 | [0,280, 0,314] | 0,419 |
| Reg. logística · Word2Vec | 0,305 | 0,457 | 0,288 | [0,271, 0,309] | 0,447 |
| SVM lineal · BERT congelado | 0,291 | 0,401 | 0,284 | [0,269, 0,303] | 0,423 |
| Reg. logística · BERT congelado | 0,289 | 0,393 | 0,276 | [0,260, 0,291] | 0,408 |
| Baseline mayoritaria | 0,005 | 0,108 | 0,005 | — | 0,021 |

![Comparación de modelos](figures/09_comparacion_modelos_nivel2.png)

La mejor configuración global por F1 macro en validación es el **fine-tuning de BERT** (0,401 frente a 0,396 de la SVM lineal sobre TF-IDF). La diferencia en validación es de medio punto, muy por debajo del ruido, así que en la práctica las dos están empatadas.

**¿Qué diferencia es significativa?** Con unos 4.800 proyectos de prueba, el semiancho del intervalo del 95 % es de unos **±1,4 puntos de exactitud** y **±1,8 puntos de F1 macro**. Como todos los modelos se evalúan sobre los mismos proyectos, las comparaciones se hacen con un *bootstrap* emparejado: una diferencia es significativa si el intervalo de la diferencia no contiene el cero.

| Fine-tuning BERT frente a… | Δ F1 macro [IC 95 %] | Δ exactitud [IC 95 %] |
|---|:---:|:---:|
| SVM lineal · TF-IDF | −0,6 [−2,9, +1,9] · **no significativa** | +8,6 [+7,2, +10,1] · significativa |
| Reg. logística · TF-IDF | +1,4 [−0,5, +3,5] · **no significativa** | +10,7 [+9,3, +12,2] · significativa |
| MLP · TF-IDF | +1,3 [−1,1, +3,9] · **no significativa** | +7,0 [+5,5, +8,4] · significativa |
| MLP · Word2Vec | +8,0 [+6,1, +9,9] · significativa | +11,1 [+9,6, +12,5] · significativa |
| MLP · BERT congelado | +9,3 [+7,2, +11,7] · significativa | +18,7 [+17,2, +20,3] · significativa |
| SVM lineal · BERT congelado | +10,5 [+8,5, +12,5] · significativa | +19,4 [+17,9, +21,1] · significativa |

La tabla completa está en [`results/bootstrap_emparejado_nivel2.csv`](results/bootstrap_emparejado_nivel2.csv).

Interpretación:

- **El fine-tuning acierta muchos más proyectos, pero no reparte mejor el acierto entre clases.** Supera a los modelos de TF-IDF en 7–11 puntos de exactitud, de forma significativa, pero su F1 macro es estadísticamente igual. La pérdida del fine-tuning no se ponderó por clases, mientras que la SVM y la regresión logística elegidas usan `class_weight="balanced"`. El modelo ajustado mejora sobre todo en las clases grandes y abandona las pequeñas: tiene F1 0 en 8 clases, frente a 4 de la SVM (sección 6.3).
- **BERT congelado es la peor representación**, por debajo incluso de Word2Vec, con los tres algoritmos (8–11 puntos menos de F1 macro que TF-IDF con el mismo algoritmo). Usado como extractor de características sin ajustar, la media de los estados ocultos de un modelo generalista no separa bien 39 áreas científicas finas: los embeddings congelados de BERT son anisótropos (apuntan en direcciones muy parecidas, como comprueba el cuaderno 05) y la media no conserva los términos técnicos raros que distinguen las clases pequeñas. La diferencia entre BERT congelado y Word2Vec está, según el algoritmo, en el límite del ruido (1–2 puntos).
- **El mismo modelo pasa de ser la peor opción a la mejor cuando se ajusta.** De BERT congelado al fine-tuning, el F1 macro sube 9–11 puntos y la exactitud casi 20. Lo que aporta el Transformer no está en sus embeddings tal cual, sino en adaptarlos a la tarea.
- **Entre modelos sobre TF-IDF, el algoritmo importa poco.** SVM, regresión logística y MLP quedan a 2,5 puntos o menos de F1 macro. Con 111.000 dimensiones dispersas, las clases son casi separables linealmente y la capa oculta del MLP no aporta nada medible.

### 6.2. Nivel 1 (6 clases): ¿cambia el ranking?

| Modelo | F1 macro nivel 2 | F1 macro nivel 1 (directo) | F1 macro nivel 1 (deducido del nivel 2) |
|---|---:|---:|---:|
| Fine-tuning BERT | 0,388 | **0,676** | 0,661 |
| SVM lineal · TF-IDF | 0,397 | 0,643 | 0,635 |
| MLP · TF-IDF | 0,379 | 0,633 | 0,645 |
| Reg. logística · TF-IDF | 0,374 | 0,628 | 0,626 |
| MLP · Word2Vec | 0,309 | 0,596 | 0,597 |
| SVM lineal · Word2Vec | 0,300 | 0,582 | 0,576 |
| Reg. logística · Word2Vec | 0,288 | 0,579 | 0,574 |
| MLP · BERT congelado | 0,298 | 0,583 | 0,562 |
| SVM lineal · BERT congelado | 0,284 | 0,577 | 0,538 |
| Reg. logística · BERT congelado | 0,276 | 0,579 | 0,550 |

![Granularidad](figures/09_granularidad.png)

- **El ranking de las tres representaciones congeladas no cambia: TF-IDF > Word2Vec ≥ BERT congelado en los dos niveles.** La distancia entre TF-IDF y las representaciones densas se reduce de 7–11 puntos a 4–7. Con seis clases muy distintas, el vocabulario general que conservan los promedios de Word2Vec y BERT basta para buena parte de las decisiones. En nivel 1, Word2Vec y BERT congelado quedan prácticamente empatados (0,577–0,596).
- **El fine-tuning sí cambia de posición.** En nivel 2 empata con la SVM sobre TF-IDF en F1 macro; en nivel 1 la supera con claridad: +3,3 puntos de F1 macro con un intervalo emparejado de [+1,3, +5,3] y +3,4 de exactitud. Con seis clases grandes, la falta de ponderación ya no le penaliza, porque no hay clases diminutas que abandonar.
- **La raíz deducida de la predicción de nivel 2 es casi tan buena como la de un modelo entrenado en nivel 1** para TF-IDF y Word2Vec (±1,2 puntos). Para BERT congelado y el fine-tuning es algo peor (1,5–4 puntos), así que en esos casos entrenar directamente con seis clases ayuda.

### 6.3. Desglose por clase

![F1 por clase](figures/09_f1_por_clase.png)

La figura y la tabla [`results/informe_por_clase_mejor.csv`](results/informe_por_clase_mejor.csv) corresponden a la mejor configuración por validación, el fine-tuning. El F1 de cada clase está muy correlacionado con su tamaño (Spearman 0,92). **Ocho clases tienen F1 0**, todas con menos de 100 proyectos de entrenamiento: *other medical sciences* (7), *veterinary sciences* (16), *environmental biotechnology* (21), *agricultural biotechnology* (23), *media and communications* (29), *other humanities* (44), *industrial biotechnology* (67) y *chemical engineering* (91). La SVM lineal sobre TF-IDF, con ponderación de clases, solo tiene 4 clases a F1 0. Esa diferencia en las clases pequeñas compensa la ventaja del fine-tuning en las grandes y explica el empate en F1 macro. *other medical sciences* tiene un único proyecto de prueba, así que su F1 solo puede valer 0 o 1 y por sí sola mueve el F1 macro 2,6 puntos (1/39). Las mejores clases del fine-tuning (*biological sciences*, *clinical medicine*, *mathematics*, *physical sciences*) rondan 0,66–0,69.

### 6.4. ¿Dónde fallan los modelos?

![Matriz de confusión](figures/09_matriz_confusion.png)

Cada error se clasifica en tres tipos:

- **Etiqueta alternativa**: la clase predicha es otra de las categorías de nivel 2 del propio proyecto, de las descartadas al quedarse con el primer término.
- **Hermana**: la clase predicha comparte raíz con la real.
- **No relacionada**: ni lo uno ni lo otro.

| Modelo | % errores | Etiqueta alternativa | Hermana | No relacionada | Exactitud relajada |
|---|---:|---:|---:|---:|---:|
| Fine-tuning BERT | **40,5** | **53,3 %** | 13,5 % | 33,2 % | **0,81** |
| MLP · TF-IDF | 47,5 | 52,9 % | 16,2 % | 30,9 % | 0,78 |
| SVM lineal · TF-IDF | 49,2 | 51,9 % | 15,8 % | 32,2 % | 0,76 |
| Reg. logística · TF-IDF | 51,3 | 51,2 % | 16,8 % | 32,0 % | 0,75 |
| MLP · Word2Vec | 51,6 | 48,7 % | 17,7 % | 33,6 % | 0,74 |
| SVM lineal · Word2Vec | 52,3 | 48,2 % | 15,9 % | 35,9 % | 0,73 |
| Reg. logística · Word2Vec | 54,3 | 45,4 % | 18,2 % | 36,4 % | 0,70 |
| MLP · BERT congelado | 59,3 | 40,8 % | 19,7 % | 39,5 % | 0,65 |
| SVM lineal · BERT congelado | 59,9 | 36,3 % | 18,4 % | 45,3 % | 0,62 |
| Reg. logística · BERT congelado | 60,7 | 35,1 % | 21,4 % | 43,5 % | 0,61 |

![Tipos de error](figures/09_tipos_error.png)

- **La mitad de los errores no son errores de contenido.** El 53 % de los errores del fine-tuning y el 52 % de los de la SVM sobre TF-IDF predicen una categoría que el proyecto sí tiene, aunque no sea la primera. Si se acepta cualquiera de las categorías del proyecto, la **exactitud relajada** sube de 0,60 a 0,81 con el fine-tuning y de 0,51 a 0,76 con la SVM. Este es el techo de la sección 3 del enunciado medido sobre nuestros datos: una parte grande del desacuerdo con la etiqueta procede de la regla «primer término», no del modelo.
- **Cuanto mejor es la representación, más «razonables» son los errores.** La fracción de etiquetas alternativas pasa del 35–41 % con BERT congelado al 45–49 % con Word2Vec, al 51–53 % con TF-IDF y al 53 % con el fine-tuning. La de errores no relacionados baja en el mismo orden.
- **Los errores restantes no son aleatorios.** Entre los errores que no son una etiqueta alternativa, el 29 % del fine-tuning y el 33 % de la SVM caen en una hermana, frente al 21,5 % que se esperaría por azar dada la frecuencia de las clases. Las confusiones más frecuentes del fine-tuning unen áreas vecinas, a veces de raíces distintas: *biological sciences* → *basic medicine* (39 proyectos), *clinical medicine* → *basic medicine* (28), *computer and information sciences* (ciencias naturales) → *electrical engineering* (ingeniería, 27) y su inversa (22). La frontera entre raíces de EuroSciVoc no coincide con la frontera del vocabulario, y eso explica que una parte de los errores «no relacionados» sean, en la práctica, confusiones entre disciplinas cercanas.

## 7. Extensión: ¿qué aporta el texto?

En el [cuaderno 10](notebooks/10_Extension_Metadatos.ipynb) se construyen tres clasificadores de nivel 2:

1. **Solo metadatos**: log del coste, log de la contribución UE, fracción financiada, duración, número de países y país coordinador, con *gradient boosting*.
2. **Solo texto**: regresión logística sobre TF-IDF.
3. **Texto + metadatos**: la misma regresión logística sobre TF-IDF concatenado con los metadatos escalados por un factor α elegido en validación.

Como aportación propia, se añade una variante que incluye el **esquema de financiación** (ERC, MSCA, SME, RIA…), sugerida por las siglas de instrumentos que aparecieron en el EDA.

| Modelo | Exactitud | F1 macro [IC 95 %] | Fracción de la mejora del texto que recupera (F1 macro) |
|---|---:|:---:|---:|
| Baseline mayoritaria | 0,108 | 0,005 | 0 % |
| Solo metadatos | 0,171 | 0,054 [0,048, 0,060] | 13,3 % |
| Metadatos + esquema de financiación | 0,181 | 0,065 [0,059, 0,073] | 16,4 % |
| Solo texto (TF-IDF) | 0,486 | 0,373 [0,355, 0,393] | 100 % |
| Texto + metadatos | 0,475 | 0,363 [0,345, 0,383] | — |

![Extensión](figures/10_extension_metadatos.png)

- **Sin leer los resúmenes se obtiene en torno a una sexta parte de lo que consigue el texto.** Los metadatos distinguen tipos de proyecto (becas individuales pequeñas frente a grandes consorcios) que se reparten de forma diferente entre áreas. Esa señal es gruesa. El esquema de financiación es la variable más útil: los instrumentos pyme y de innovación tienen el doble de proyectos de ingeniería que las becas ERC, que se concentran en ciencias naturales.
- **Combinar no ayuda.** El modelo combinado es 1,0 punto peor en F1 macro que el de solo texto, con un intervalo emparejado de [−2,2, −0,1]: una diferencia pequeña pero significativa. Lo que los metadatos saben del área ya está implícito en el texto, y las columnas añadidas solo aportan ruido. Es un resultado negativo, pero responde a la pregunta: la clasificación temática depende del contenido del resumen.

## 8. Conclusiones

1. **Dos modelos empatan en F1 macro de nivel 2: el fine-tuning de BERT (0,388, IC 95 % 0,371–0,411) y una SVM lineal sobre TF-IDF** con unigramas, bigramas y ponderación de clases (0,397, IC 0,377–0,415). La diferencia, −0,6 puntos, no es significativa. El fine-tuning sí acierta muchos más proyectos (exactitud 0,595 frente a 0,508) y es claramente el mejor en nivel 1 (F1 macro 0,676 frente a 0,643). Por coste, la SVM se entrena en segundos en CPU; el fine-tuning necesita una GPU y media hora por nivel.
2. **Entre las representaciones congeladas, TF-IDF gana con claridad** y el ranking TF-IDF > Word2Vec ≥ BERT congelado se mantiene en los dos niveles. Con la representación fija, el algoritmo importa poco: las diferencias entre modelos sobre TF-IDF están dentro del ruido de la partición de prueba.
3. **Un Transformer aporta cuando se ajusta a la tarea, no como extractor de características.** BERT congelado es la peor representación; el mismo modelo con fine-tuning gana 9–11 puntos de F1 macro y casi 20 de exactitud.
4. **El fine-tuning sin ponderar por clases sacrifica las clases pequeñas.** Tiene F1 0 en 8 de las 39 clases frente a 4 de la SVM, y eso anula su ventaja en F1 macro.
5. **El rendimiento absoluto está limitado por la definición de la etiqueta.** Dos tercios de los proyectos pertenecen a varias áreas, y la mitad de los errores consisten en predecir otra de ellas. La exactitud relajada de 0,81 del fine-tuning indica que acierta una de las áreas reales del proyecto en cuatro de cada cinco casos.
6. **Los metadatos administrativos aportan poco** y no mejoran al modelo de texto.

### Limitaciones

- **Fine-tuning sin búsqueda de hiperparámetros ni ponderación de clases.** Por coste de GPU se usaron los valores estándar de BERT. En nivel 2 el F1 macro de validación seguía subiendo en la última época (0,401 en la época 4), así que más épocas, una pérdida ponderada o un ajuste del umbral por clase probablemente mejorarían su F1 macro. No se ha comprobado.
- **BERT congelado con una sola configuración.** Se usa `bert-base-uncased` con la media de la última capa. Otras capas, otra agregación o un modelo de dominio científico (SciBERT) podrían dar una representación congelada mejor.
- **Una sola partición.** Los hiperparámetros se eligen con una única partición de validación y no con validación cruzada, por el coste de los modelos neuronales. Las diferencias entre configuraciones de menos de 1–2 puntos en validación no son fiables. La elección del fine-tuning como mejor configuración global se apoya en medio punto de F1 macro en validación, dentro de ese margen.
- **Clases muy pequeñas.** Con 1–5 proyectos de prueba, el F1 de las clases pequeñas es muy ruidoso y pesa 1/39 en el F1 macro.
- **Etiquetas generadas en parte a partir del mismo texto.** Según el enunciado, los términos EuroSciVoc se sugirieron automáticamente desde las descripciones. Los resúmenes con plantilla de los instrumentos pyme son un ejemplo de señal que procede de la forma del texto y no de su contenido científico.
- **Reproducibilidad.** Word2Vec con dos hilos no es determinista bit a bit aunque se fije la semilla: al regenerar las representaciones para incorporar BERT, las cifras de Word2Vec variaron en torno a un punto respecto a una ejecución anterior. El fine-tuning en GPU tampoco es determinista bit a bit. Las conclusiones no dependen de esas variaciones.

## Reconocimiento de autoría

El pipeline mínimo de spaCy del cuaderno 04 sigue el ejemplo del apéndice A.1 del enunciado. El resto del código usa únicamente las APIs públicas de pandas, scikit-learn, spaCy, Gensim, PyTorch y Hugging Face Transformers, citadas en `requirements.txt`. Parte del código y de la redacción de los cuadernos 03 a 10 y de este informe se elaboró con ayuda de un asistente de IA (Claude, de Anthropic) y fue revisada por el equipo.
