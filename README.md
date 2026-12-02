# Comparación de NN y PINN en un sistema depredador-presa

Proyecto final de Fundamentos de Ciencias de Sistemas, Ingeniería de Sistemas.  
**Autor:** Pablo Garzon Gomez  
**Código estudiantil:** 20232020341  
**Universidad:** Universidad Distrital Francisco José de Caldas  
**Profesor:** Duvan Andres Tellez Castro

El programa compara una red neuronal convencional (NN) y una red informada por la física (PINN) al predecir las poblaciones de presas y depredadores a partir de pocas observaciones con ruido.

## Ejecución en Windows

El proyecto se ejecutó con Python 3.12.5. Abre PowerShell en la carpeta que contiene main.py. Si acabas de clonar el repositorio, crea el entorno virtual e instala las dependencias dentro de él:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Para ejecutar todos los experimentos:

~~~powershell
.\.venv\Scripts\python.exe main.py
~~~

Si ya tienes el entorno preparado, puedes usar directamente el último comando. El programa imprime «Experimentos terminados» cuando guarda los resultados.

## Organización del código

| Archivo | Función |
| --- | --- |
| config.py | Define los parámetros del sistema, la semilla y la configuración de entrenamiento. |
| model.py | Resuelve el sistema con SciPy y define y entrena las redes con PyTorch. Calcula el residuo de la PINN mediante diferenciación automática. |
| main.py | Genera las observaciones con ruido usando NumPy y coordina los experimentos. |
| results.py | Calcula el error normalizado con NumPy, escribe los CSV y genera las gráficas con Matplotlib. |

La referencia se obtiene con RK45 en el intervalo de 0 a 200 unidades de tiempo. Las redes reciben los mismos datos con ruido en la primera mitad del intervalo, comparten arquitectura e inicialización y usan la semilla 2026. Se comparan 5, 10, 20 y 50 observaciones. Con 20 observaciones también se evalúan los puntos de colocación globales y restringidos, y tres horizontes de predicción. Los tiempos de entrenamiento dependen del equipo.

## Archivos que genera el programa

El repositorio incluye los resultados de una ejecución. Al ejecutar el programa, los archivos se vuelven a generar en la carpeta [outputs/](outputs/).

| Archivo | Contenido |
| --- | --- |
| [errores_por_N.csv](outputs/errores_por_N.csv) | Error por estado, modelo, zona y cantidad de observaciones. |
| [papel_colocacion.csv](outputs/papel_colocacion.csv) | Comparación entre la NN y las PINN global y restringida. |
| [horizontes.csv](outputs/horizontes.csv) | Errores a 25, 50 y 100 unidades de tiempo, sin volver a entrenar. |
| [tiempos_entrenamiento.csv](outputs/tiempos_entrenamiento.csv) | Tiempo de entrenamiento y pérdida final. |
| [solucion_referencia.png](outputs/solucion_referencia.png) | Trayectorias de referencia y plano de fase. |
| [predicciones_N20.png](outputs/predicciones_N20.png) | Predicciones de presas y depredadores para 20 observaciones. |
