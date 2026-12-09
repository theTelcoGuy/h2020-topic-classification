# Análisis temático de proyectos H2020

El proyecto estudia la clasificación de proyectos de investigación de Horizonte 2020 a partir de sus resúmenes. La taxonomía EuroSciVoc aporta la categoría objetivo de segundo nivel y la categoría de primer nivel de la misma rama. Se selecciona el primer código del proyecto que permite recuperar una categoría válida de segundo nivel.

Se comparan tres representaciones del texto (TF-IDF, Word2Vec y embeddings contextuales de BERT) y cuatro familias de modelos: regresión logística, SVM lineal, una red neuronal en PyTorch y BERT con fine-tuning. Después se analiza dónde y por qué fallan. Este README es el informe del proyecto. Las cifras y figuras proceden de los cuadernos de `notebooks/`, y las tablas completas están en `results/`.

> **Estado de los experimentos con GPU.** Los cuadernos [05](notebooks/05_Embeddings_Contextuales_Colab.ipynb) (BERT congelado) y [08](notebooks/08_FineTuning_Colab.ipynb) (fine-tuning) necesitan una GPU y se ejecutan en Google Colab. Mientras sus salidas no se copien al repositorio, los cuadernos 06, 07 y 09 omiten esas filas y lo indican. Las tablas de este informe recogen los experimentos ya ejecutados: TF-IDF y Word2Vec.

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
| **TF-IDF** | `min_df=5` y `max_df=0,5`, que elimina las palabras vacías del dominio; tf sublineal; normalización ℓ2. Los unigramas más bigramas mejoran el F1 macro de validación de 0,324 a 0,366 frente a solo unigramas, con un clasificador lineal fijo, así que se eligen | 111.239 (0,15 % no nulos) |
| **Word2Vec** | Entrenado con este corpus (solo entrenamiento) porque el vocabulario es muy técnico. Skip-gram de 300 dimensiones, ventana 8, `min_count=5` y 10 épocas. Cada documento es la media de los vectores de sus lemas. Las palabras fuera de vocabulario se ignoran (2,6 % de los tokens en entrenamiento, 3,5 % en validación y prueba). Los documentos sin palabras conocidas reciben el vector nulo (1 caso) | 300 |
| **BERT congelado** | `bert-base-uncased` sobre el texto original. Media de la última capa ponderada por la máscara de atención (no `[CLS]`, que sin fine-tuning no resume bien el documento). Los resúmenes de más de 510 tokens se dividen en ventanas de 510 con un solapamiento de 64 y se promedian | 768 |

Los vecinos de Word2Vec confirman que capta la semántica del dominio. Por ejemplo, *photovoltaic* → *solar*, *multijunction*, *opv*, y *manuscript* → *codex*, *scribe*, *genizah*.

![Proyección de las representaciones](figures/04_proyeccion_representaciones.png)

## 5. Modelos

| Modelo | Hiperparámetros explorados (validación) | Elegidos en nivel 2 |
|---|---|---|
| Regresión logística multinomial ([06](notebooks/06_Modelos_ScikitLearn.ipynb)) | `C` ∈ {0,1, 1, 10, 100} × `class_weight` ∈ {ninguno, balanced} | TF-IDF: C=1, balanced · W2V: C=0,1, ninguno |
| SVM lineal ([06](notebooks/06_Modelos_ScikitLearn.ipynb)) | `C` ∈ {0,01, 0,1, 1} × `class_weight` | TF-IDF: C=0,1, balanced · W2V: C=0,1, ninguno |
| MLP en PyTorch ([07](notebooks/07_Red_Neuronal_PyTorch.ipynb)) | *dropout* ∈ {0,2, 0,5} × ponderación de la pérdida; época por parada temprana (paciencia 5) | TF-IDF: 0,5, balanceada, época 4 · W2V: 0,2, ninguna, época 5 |
| Fine-tuning de BERT ([08](notebooks/08_FineTuning_Colab.ipynb)) | lr 2·10⁻⁵, 4 épocas, lote 16, 512 tokens; época por F1 macro en validación | pendiente de Colab |

El MLP tiene una capa oculta de 512 unidades (Linear → ReLU → Dropout → Linear) y se entrena con AdamW. Con TF-IDF, la primera capa se implementa con `nn.EmbeddingBag` ponderado por los valores TF-IDF y `SparseAdam`, que es equivalente a una capa lineal sobre la matriz dispersa. Así solo se actualizan los pesos de los términos presentes en cada lote, y cada época tarda unos 8 s en CPU frente a más de un minuto con la capa densa.

![Curvas de validación](figures/06_curvas_validacion.png)

![Curvas de aprendizaje del MLP](figures/07_curvas_aprendizaje.png)

Las curvas de aprendizaje muestran un sobreajuste rápido. La pérdida de validación toca su mínimo hacia la época 4–5 y después sube, mientras la de entrenamiento sigue bajando. Con TF-IDF, la red tiene 57 millones de parámetros para 22.000 ejemplos.

## 6. Resultados

### 6.1. Nivel 2 (39 clases)

| Modelo | F1 macro val | Exactitud test | **F1 macro test** | IC 95 % F1 macro | F1 ponderado test |
|---|---:|---:|---:|:---:|---:|
| **SVM lineal · TF-IDF** | **0,396** | 0,509 | **0,398** | [0,377, 0,415] | 0,518 |
| MLP · TF-IDF | 0,392 | **0,531** | 0,380 | [0,359, 0,400] | **0,530** |
| Reg. logística · TF-IDF | 0,388 | 0,486 | 0,373 | [0,355, 0,393] | 0,493 |
| MLP · Word2Vec | 0,325 | 0,481 | 0,314 | [0,296, 0,334] | 0,473 |
| SVM lineal · Word2Vec | 0,305 | 0,481 | 0,302 | [0,285, 0,319] | 0,470 |
| Reg. logística · Word2Vec | 0,304 | 0,462 | 0,295 | [0,277, 0,315] | 0,453 |
| Baseline mayoritaria | 0,005 | 0,108 | 0,005 | — | 0,021 |
| BERT congelado (3 algoritmos) | pendiente | | | | |
| Fine-tuning BERT | pendiente | | | | |

![Comparación de modelos](figures/09_comparacion_modelos_nivel2.png)

**¿Qué diferencia es significativa?** Con unos 4.800 proyectos de prueba, el semiancho del intervalo del 95 % es de unos **±1,4 puntos de exactitud** y **±1,9 puntos de F1 macro**. Como todos los modelos se evalúan sobre los mismos proyectos, las comparaciones se hacen con un *bootstrap* emparejado: una diferencia es significativa si el intervalo de la diferencia no contiene el cero.

| SVM lineal · TF-IDF frente a… | Δ F1 macro [IC 95 %] | Δ exactitud [IC 95 %] |
|---|:---:|:---:|
| MLP · TF-IDF | +1,7 [−0,4, +3,7] · **no significativa** | −2,2 [−3,2, −1,2] · significativa |
| Reg. logística · TF-IDF | +2,1 [+0,3, +3,9] · significativa | +2,3 [+1,5, +3,1] · significativa |
| MLP · Word2Vec | +8,1 [+5,9, +10,4] · significativa | +2,9 [+1,6, +4,1] · significativa |
| SVM lineal · Word2Vec | +9,5 [+7,4, +11,7] · significativa | +2,8 [+1,6, +4,1] · significativa |

Interpretación:

- **La representación importa más que el algoritmo.** Con el mismo algoritmo, TF-IDF supera a Word2Vec en 6,5–10 puntos de F1 macro. Con la misma representación, los algoritmos difieren en 2,5 puntos o menos. Al promediar 160 lemas, Word2Vec diluye los términos muy específicos que separan las clases pequeñas, y un clasificador más flexible no recupera esa información. El MLP sobre Word2Vec mejora en 1–2 puntos a los lineales, pero se queda lejos de TF-IDF.
- **La SVM lineal y el MLP sobre TF-IDF son equivalentes en F1 macro.** El MLP acierta más proyectos de las clases grandes (+2,2 puntos de exactitud, significativa), mientras que la SVM reparte mejor el acierto entre clases. Con 111.000 dimensiones dispersas, las clases son casi separables linealmente y la capa oculta no aporta nada medible.

### 6.2. Nivel 1 (6 clases): ¿cambia el ranking?

| Modelo | F1 macro nivel 2 | F1 macro nivel 1 (directo) | F1 macro nivel 1 (deducido del nivel 2) |
|---|---:|---:|---:|
| SVM lineal · TF-IDF | 0,398 | **0,643** | 0,636 |
| MLP · TF-IDF | 0,380 | 0,637 | 0,648 |
| Reg. logística · TF-IDF | 0,373 | 0,636 | 0,626 |
| MLP · Word2Vec | 0,314 | 0,607 | 0,596 |
| Reg. logística · Word2Vec | 0,295 | 0,586 | 0,578 |
| SVM lineal · Word2Vec | 0,302 | 0,581 | 0,588 |

![Granularidad](figures/09_granularidad.png)

**El ranking de las representaciones no cambia: TF-IDF > Word2Vec con los tres algoritmos y en los dos niveles.** La distancia entre ellas se reduce de 6,5–10 puntos a 3–6. Con solo seis clases muy distintas, el vocabulario general que conserva el promedio de Word2Vec basta para buena parte de las decisiones. La raíz deducida de la predicción de nivel 2 es tan buena como la de un modelo entrenado directamente en nivel 1, con diferencias de ±1,2 puntos en ambos sentidos. Por tanto, entrenar con 39 clases no añade errores entre raíces.

### 6.3. Desglose por clase

![F1 por clase](figures/09_f1_por_clase.png)

El F1 de cada clase está muy correlacionado con su tamaño (Spearman 0,82). Tres clases con menos de 25 proyectos de entrenamiento tienen F1 0: *other medical sciences*, *environmental biotechnology* y *agricultural biotechnology*. *other medical sciences* tiene un solo proyecto de prueba, así que su F1 solo puede valer 0 o 1 y por sí sola desplaza el F1 macro 2,6 puntos (1/39). Las mejores clases (*clinical medicine*, *physical sciences*, *medical biotechnology*) superan 0,6. La tabla completa está en [`results/informe_por_clase_mejor.csv`](results/informe_por_clase_mejor.csv).

### 6.4. ¿Dónde fallan los modelos?

![Matriz de confusión](figures/09_matriz_confusion.png)

Cada error se clasifica en tres tipos:

- **Etiqueta alternativa**: la clase predicha es otra de las categorías de nivel 2 del propio proyecto, de las descartadas al quedarse con el primer término.
- **Hermana**: la clase predicha comparte raíz con la real.
- **No relacionada**: ni lo uno ni lo otro.

| Modelo | % errores | Etiqueta alternativa | Hermana | No relacionada | Exactitud relajada |
|---|---:|---:|---:|---:|---:|
| SVM lineal · TF-IDF | 49,1 | **52,0 %** | 15,8 % | 32,2 % | **0,76** |
| MLP · TF-IDF | 46,9 | 53,2 % | 15,9 % | 30,9 % | 0,78 |
| Reg. logística · TF-IDF | 51,4 | 51,1 % | 16,8 % | 32,1 % | 0,75 |
| MLP · Word2Vec | 51,9 | 48,7 % | 16,5 % | 34,8 % | 0,73 |

![Tipos de error](figures/09_tipos_error.png)

- **La mitad de los errores no son errores de contenido.** El 52 % de los errores del mejor modelo predicen una categoría que el proyecto sí tiene, aunque no sea la primera. Si se acepta cualquiera de las categorías del proyecto, la **exactitud relajada** sube de 0,51 a 0,76. Este es el techo de la sección 3 del enunciado medido sobre nuestros datos. Una parte grande del desacuerdo con la etiqueta procede de la regla «primer término», no del modelo.
- **Los modelos con mejor representación cometen más errores «razonables».** La fracción de etiquetas alternativas sube del 46–49 % con Word2Vec al 51–53 % con TF-IDF, y la de errores no relacionados baja.
- **Los errores restantes no son aleatorios.** Entre los errores que no son una etiqueta alternativa, el 33 % caen en una hermana, frente al 21,5 % que se esperaría por azar dada la frecuencia de las clases. Las confusiones más frecuentes unen áreas vecinas aunque pertenezcan a raíces distintas de la taxonomía: *biological sciences* → *basic medicine* (44 proyectos), *computer and information sciences* (ciencias naturales) → *electrical engineering* (ingeniería), *chemical sciences* → *environmental engineering*. La frontera entre raíces de EuroSciVoc no coincide con la frontera del vocabulario, y eso explica que una parte de los errores «no relacionados» sean, en la práctica, confusiones entre disciplinas cercanas.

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

1. El mejor modelo medido es una **SVM lineal sobre TF-IDF** con unigramas y bigramas y ponderación de clases. Obtiene un F1 macro de **0,398** (IC 95 % 0,377–0,415) y una exactitud de 0,509 en nivel 2. En nivel 1 alcanza 0,643 y 0,696.
2. **La representación determina el rendimiento más que el algoritmo**: TF-IDF supera a Word2Vec medio en todos los casos de forma significativa. Entre algoritmos sobre TF-IDF, las diferencias son del orden del ruido de la partición de prueba. El ranking de representaciones se mantiene al pasar de 39 a 6 clases.
3. **El rendimiento absoluto está limitado por la definición de la etiqueta.** Dos tercios de los proyectos pertenecen a varias áreas, y la mitad de los errores consisten en predecir otra de ellas. La exactitud relajada de 0,76 indica que el modelo identifica una de las áreas reales del proyecto en tres de cada cuatro casos.
4. **Los metadatos administrativos aportan poco** y no mejoran al modelo de texto.

### Limitaciones

- **Embeddings contextuales y fine-tuning pendientes de ejecución en GPU.** Los cuadernos 05 y 08 están preparados para Colab y el resto del pipeline los incorpora automáticamente. Hasta que se ejecuten, la comparación con los Transformers no está en este informe. Cuando se ejecuten, habrá que comprobar con el mismo bootstrap emparejado si su ventaja sobre TF-IDF supera el umbral de unos ±1,9 puntos.
- **Una sola partición.** Los hiperparámetros se eligen con una única partición de validación y no con validación cruzada, por el coste de los modelos neuronales. Las diferencias entre configuraciones de menos de 1–2 puntos en validación no son fiables.
- **Clases muy pequeñas.** Con 1–5 proyectos de prueba, el F1 de las clases pequeñas es muy ruidoso y pesa 1/39 en el F1 macro.
- **Etiquetas generadas en parte a partir del mismo texto.** Según el enunciado, los términos EuroSciVoc se sugirieron automáticamente desde las descripciones. Los resúmenes con plantilla de los instrumentos pyme son un ejemplo de señal que procede de la forma del texto y no de su contenido científico.
- **Reproducibilidad de Word2Vec.** Con dos hilos de entrenamiento no es determinista bit a bit, aunque se fije la semilla. Las diferencias entre ejecuciones son pequeñas.

## Reconocimiento de autoría

El pipeline mínimo de spaCy del cuaderno 04 sigue el ejemplo del apéndice A.1 del enunciado. El resto del código usa únicamente las APIs públicas de pandas, scikit-learn, spaCy, Gensim, PyTorch y Hugging Face Transformers, citadas en `requirements.txt`. Parte del código y de la redacción de los cuadernos 03 a 10 y de este informe se elaboró con ayuda de un asistente de IA (Claude, de Anthropic) y fue revisada por el equipo.
