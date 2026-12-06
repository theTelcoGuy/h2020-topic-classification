# Análisis temático de proyectos H2020

El proyecto estudia la clasificación de proyectos de investigación de Horizonte 2020 a partir de sus resúmenes. La taxonomía EuroSciVoc aporta la categoría objetivo de segundo nivel y la categoría de primer nivel de la misma rama. Se selecciona el primer código del proyecto que permite recuperar una categoría válida de segundo nivel.

## Reproducción

Con un entorno virtual activo, instala las dependencias de `requirements.txt` y abre los cuadernos con ese intérprete de Python. Coloca los extractos `projects.xlsx` y `SciVocCodes.xlsx` en `data/`. Se pueden ejecutar todas las celdas desde la raíz del repositorio o desde `notebooks/`.

1. [Diagnóstico de los datos](notebooks/01_EDA_Preparacion.ipynb) comprueba el esquema, los valores ausentes, los duplicados y la jerarquía.
2. [Etiquetado EuroSciVoc](notebooks/02_Etiquetado.ipynb) construye el dataset supervisado, audita las exclusiones y exporta los resultados a `data/processed/`.

El extracto analizado contiene 35.378 proyectos. El conjunto supervisado reúne 31.982 proyectos, con 6 clases de primer nivel y 39 de segundo. Los Excel de entrada y las exportaciones se conservan localmente.

Los datos de proyectos proceden de CORDIS. Los cuadernos trabajan con el extracto facilitado para el proyecto, en formato Excel. [Datos de proyectos Horizonte 2020 en CORDIS](https://data.europa.eu/data/datasets/cordish2020projects)
