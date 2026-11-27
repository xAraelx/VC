# Práctica 5

Este repositorio contiene el cuaderno `VC_P5.ipynb`, que reúne los dos prototipos de biometría facial de la práctica 5:

- **Proyecto 1 — Memes según gestos y emociones:** muestra memes al lado de la cara en la imagen de la webcam según la expresión facial y los gestos de las manos. No entrena nada: combina tres modelos preentrenados (DeepFace, MediaPipe Face Landmarker y MediaPipe Gesture Recognizer).
- **Proyecto 2 — Portero de discoteca:** estima la edad, el género y la etnia de una cara con modelos entrenados por nosotros sobre UTKFace y decide si la persona puede pasar según unas reglas configurables. Se comparan tres enfoques propios (características clásicas con SVM, características clásicas con una red densa y una CNN con *transfer learning*) entre sí y con `DeepFace.analyze`.

### Autores:
- [Sergio Rodriguez Rubio](https://github.com/SergioRodriguezEnt)
- [Arael Jesús Almeida González](https://github.com/xAraelx)

------

## Índice

1. [Estructura de la carpeta](#estructura-de-la-carpeta)
2. [Recursos necesarios](#recursos-necesarios)
3. [Proyecto 1 — Memes según gestos y emociones](#proyecto-1--memes-según-gestos-y-emociones)
   - [Modelos y clases](#modelos-y-clases)
   - [Calibración y reglas de las expresiones](#calibración-y-reglas-de-las-expresiones)
   - [Decisión y suavizado](#decisión-y-suavizado)
   - [Rendimiento en vivo](#rendimiento-en-vivo)
4. [Proyecto 2 — Portero de discoteca](#proyecto-2--portero-de-discoteca)
   - [Dataset](#dataset-utkface)
   - [Esquema de validación y métricas](#esquema-de-validación-y-métricas)
   - [Entrenar o cargar los modelos](#entrenar-o-cargar-los-modelos)
   - [Resultados y cómo regenerarlos](#resultados-y-cómo-regenerarlos)
   - [A. Características clásicas + SVM / KNN](#a-características-clásicas--svm--knn)
   - [B. Características clásicas + red densa](#b-características-clásicas--red-densa-mlp)
   - [C. CNN con *transfer learning*](#c-cnn-con-transfer-learning-mobilenetv2)
   - [D. DeepFace](#d-comparación-con-deepfaceanalyze)
   - [E. Comparativa final](#e-comparativa-final)
   - [F. Programa portero](#f-programa-portero)
   - [Simulación con caras del dataset](#simulación-con-caras-del-dataset)
5. [Referencias](#referencias)

------

## Estructura de la carpeta

```
P5
|- VC_P5.ipynb                     #Cuaderno jupyter con los dos proyectos
|- README.md                       #Descripción de la solución
|- memes/                          #Imágenes de los memes, una subcarpeta por clase (memes/happy/, memes/guino/, memes/Thumb_Up/...)
|- portero/
    |- fondo/                      #Imagen de fondo de la escena del portero
    |- aceptado/                   #Imágenes que se muestran cuando la persona pasa
    |- rechazado/                  #Imágenes genéricas de rechazo (si un motivo no tiene las suyas)
        |- <carpeta>/              #Imágenes de cada regla de rechazo, con la carpeta indicada en la regla (p. ej. menor_de_edad/)
|- models/                         #Modelos de MediaPipe (face_landmarker.task, gesture_recognizer.task); se descargan solos
|- UTKFace/                        #Dataset UTKFace "Aligned & Cropped Faces" (no incluido: hay que descargarlo, ver Dataset)
|- cache/                          #Imágenes, características, predicciones y tiempos ya calculados; los genera el cuaderno
|- modelos_entrenados/             #modelo_A.joblib, modelo_B.keras + .joblib, modelo_C.keras e historial_B/C.json (no incluidos por su tamaño)
|- results/                        #Lo genera el cuaderno, salvo los diagramas de flujo
    |- metricas.md                 #Todas las tablas del README en Markdown (k-fold, test, errores, etnias, simulación)
    |- kfold.csv, test.csv         #k-fold (media y desviación) y métricas en el test de cada método
    |- simulacion.csv              #Diapositivas de la simulación del portero
    |- distribucion_utkface.png    #Distribución de edad, género y etnia del dataset
    |- confusion_A.png ... confusion_D.png   #Matrices de confusión de cada método en el test
    |- curvas_B.png, curvas_C.png  #Curvas de aprendizaje de B y C (C: cabeza + fine-tuning)
    |- comparativa.png             #Gráfica comparativa de los cuatro métodos en el test
    |- flujo_B_mlp.png, flujo_C_cnn.png   #Diagramas del flujo de datos de B y C (no los genera el cuaderno)
```

`UTKFace/`, `cache/` y `modelos_entrenados/` no están en el repositorio por su tamaño. La caché y los modelos se generan al ejecutar el cuaderno; con los modelos ya entrenados no hace falta repetir el entrenamiento (ver [Entrenar o cargar los modelos](#entrenar-o-cargar-los-modelos)).

## Recursos necesarios

Se ha usado un *environment* `VC_P5` con Python 3.11:

- `pip install deepface tf-keras mediapipe opencv-python` para el Proyecto 1 (y la sección D del Proyecto 2).
- `pip install scikit-learn scikit-image pandas matplotlib tqdm joblib` para las secciones A y B.
- PyTorch con CUDA ([instrucciones](https://pytorch.org/get-started/locally/)) para entrenar B y C en la GPU.
- El dataset UTKFace para el Proyecto 2, que hay que descargar aparte (ver [Dataset: UTKFace](#dataset-utkface)).

**Keras con dos motores a la vez.** B y C usan Keras 3 con PyTorch como motor (`KERAS_BACKEND="torch"`), porque TensorFlow en Windows no usa la GPU. DeepFace, en cambio, necesita `tf.keras` con TensorFlow: con Keras 3 + PyTorch devuelve tensores de CUDA y falla (`can't convert cuda:0 device type tensor to numpy`). Por eso la primera celda fija `KERAS_BACKEND="torch"` y `TF_USE_LEGACY_KERAS=1` antes de cualquier import, e importa MediaPipe antes que TensorFlow y PyTorch para evitar conflictos de DLL en Windows. Si se cambia alguna de estas variables hay que reiniciar el kernel.

**Orden de ejecución.** Las dos primeras celdas son comunes a los dos proyectos y van siempre primero: la de configuración y la de **utilidades comunes** (imports generales, lectura de imágenes con rutas con tildes y PNG con transparencia, colocación de imágenes al lado de la cara, texto con tildes, alineado de la cara, MediaPipe y webcam).

> Los dos proyectos abren la webcam y bloquean el cuaderno hasta pulsar `q` (o cerrar la ventana), así que no conviene usar "Ejecutar todo": hay que ir sección a sección.

**Ventanas redimensionables.** Las ventanas de los dos proyectos (y la de la simulación del portero) se pueden redimensionar: la imagen se escala al tamaño de la ventana **manteniendo su proporción** y el hueco sobrante se rellena con bandas negras. Se calcula a mano en cada fotograma en lugar de usar `cv2.WINDOW_KEEPRATIO`, que en Windows no siempre se respeta.

### Equipo de pruebas

| Componente | Valor |
|---|---|
| SO | Windows |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| Python | 3.11 |
| Motor de Keras | PyTorch (CUDA) |

------

## Proyecto 1 — Memes según gestos y emociones

<!-- Añadir aquí un gif de demostración, p. ej. ![Demostración](results/memes.gif) -->

### Modelos y clases

El prototipo no entrena ningún modelo: combina tres modelos preentrenados, cada uno con sus propias clases.

| Modelo | Qué aporta | Clases |
|---|---|---|
| **MediaPipe Gesture Recognizer** | Gesto de cada mano (hasta 2) | `Thumb_Up`, `Thumb_Down`, `Victory`, `Pointing_Up`, `Open_Palm`, `Closed_Fist`, `ILoveYou` |
| **MediaPipe Face Landmarker** | 478 puntos de la cara y 52 *blendshapes* | `guino`, `flipando`, `mofletes`, `beso`, `lengua` (reglas propias) |
| **DeepFace** | Probabilidad de cada emoción | `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral` |

Los memes se leen de `memes/<clase>/`, con una carpeta por clase y tantas imágenes como se quiera (PNG con transparencia o JPG). Cuando cambia la clase se eligen al azar entre 2 y 3 imágenes de su carpeta (configurable por clase en `NUM_MEMES_PER_LABEL`) y se colocan **en columna al lado de la cara**, en el lado con más espacio libre; si no caben, se reducen. Una clase sin carpeta simplemente no muestra meme.

### Calibración y reglas de las expresiones

Cada cara es distinta en reposo (hay quien tiene la boca algo abierta o las cejas altas), así que unos umbrales fijos funcionan bien con unas personas y mal con otras. Por eso, **al arrancar hay 2 segundos de calibración con la cara neutra** (y se puede repetir con la tecla `c`): se guarda la mediana de cada señal y las reglas miden **cuánto sube cada señal respecto a ese reposo**.

| Clase | Regla (subida respecto a la cara neutra) | Umbral |
|---|---|---|
| `guino` | diferencia de cierre entre los dos ojos, con un ojo bastante cerrado | 0,30 |
| `flipando` | boca abierta (`jawOpen`) **y** cejas levantadas u ojos muy abiertos | 0,25 |
| `mofletes` | `cheekPuff`, **o** ensanchamiento de la cara a la altura de las mejillas; con la boca cerrada y sin sonreír | 0,15 / 3 % |
| `beso` | labios en forma de beso (`mouthPucker`) con la boca cerrada | 0,25 |
| `lengua` | fracción del interior de la boca con color de lengua (rosa/rojo saturado) | 0,25 |

Dos de las reglas no usan directamente un *blendshape*:

- **Lengua:** el modelo de *blendshapes* de MediaPipe **no tiene `tongueOut`** (en su lugar tiene `_neutral`), así que una regla basada en él no se activaría nunca. Se detecta por color dentro del contorno interior de los labios. Es la regla más experimental.
- **Mofletes:** `cheekPuff` se mueve muy poco al inflar los mofletes, así que también se mide el ancho de la cara a la altura de las mejillas (cuatro pares de puntos del contorno), dividido entre la distancia entre los ojos para que no dependa de la distancia a la cámara. Para no confundirlo con una sonrisa, que también ensancha las mejillas, solo cuenta con la boca cerrada y sin sonreír.

**Emociones.** DeepFace confunde a menudo neutral, triste y miedo, y la emoción de un solo fotograma es muy inestable. Por eso:
- analiza la **cara alineada** (ojos horizontales, recorte de 224×224) en lugar de un recorte sin alinear;
- se **promedian sus probabilidades** en los últimos 4 análisis y cada emoción tiene su propio umbral (p. ej. 0,50 para `happy`, 0,15 para `disgust`, 0,75 para `neutral`);
- se **combina con señales de los *blendshapes***, más estables para algunas emociones: sonrisa (`happy`), cejas arriba con boca u ojos abiertos (`surprise`), ceño (`angry`), comisuras hacia abajo (`sad`) y nariz arrugada (`disgust`). Cuenta la mayor de las dos puntuaciones.

### Decisión y suavizado

Cada clase tiene una **puntuación en la que 1,0 es su umbral**, lo que permite comparar señales muy distintas (probabilidades de DeepFace, *blendshapes*, confianza del gesto). En cada fotograma:

1. Las señales de la cara se suavizan con una media móvil exponencial.
2. Entre las clases que superan 1,0 se elige por prioridad: **gesto de mano > expresión > emoción**, y `neutral` la última. El gesto es lo más deliberado, así que manda sobre la cara.
3. **Histéresis:** una clase nueva tiene que ganar 4 fotogramas seguidos para mostrarse, y la clase mostrada se mantiene mientras su puntuación no baje de 0,75. Así el meme no parpadea cuando una señal oscila alrededor del umbral. Si no hay ninguna clase durante 10 fotogramas, se quitan los memes.

Los memes se eligen solo cuando cambia la clase; si se eligieran en cada fotograma cambiarían de imagen continuamente.

**Modo depuración (tecla `d`):** muestra una barra por clase con su puntuación, la línea del umbral (1,0) y la de la histéresis, y una línea con las dos señales de los mofletes. Sirve para ajustar los umbrales (`FACE_THRESHOLDS`, `EMO_THRESHOLDS`, `EMO_BS_THRESHOLDS`) viendo los valores reales delante de la cámara.

### Rendimiento en vivo

DeepFace es con diferencia el modelo más lento, así que:
- se ejecuta en un **hilo aparte** (`EmotionWorker`), de modo que el vídeo no se congela mientras analiza;
- solo se le envía una cara cada 3 fotogramas, y siempre la más reciente;
- recibe la cara ya alineada a partir de los puntos de MediaPipe, con `detector_backend="skip"`, para no detectarla dos veces.

Los dos modelos de MediaPipe se ejecutan en modo vídeo en cada fotograma.

------

## Proyecto 2 — Portero de discoteca

### Dataset: UTKFace

Se usa la versión *Aligned & Cropped Faces* de [UTKFace](https://susanqq.github.io/UTKFace/): **23 705 caras** de 200×200 px, con la edad, el género y la etnia en el nombre del archivo (`edad_género_etnia_fecha.jpg.chip.jpg`; género 0 = hombre, 1 = mujer; etnia 0 = White, 1 = Black, 2 = Asian, 3 = Indian, 4 = Others). El enlace de Google Drive de la página oficial ya no funciona; hay una copia del mismo archivo en [Hugging Face](https://huggingface.co/datasets/py97/UTKFace-Cropped).

**Paso necesario: descargar el dataset.** No está en el repositorio (su licencia solo permite uso no comercial y no permite redistribuirlo), así que hay que descargarlo antes de ejecutar el Proyecto 2:

1. Descargar [`UTKFace.tar.gz`](https://huggingface.co/datasets/py97/UTKFace-Cropped/resolve/main/UTKFace.tar.gz) (~100 MB) desde [la página del archivo en Hugging Face](https://huggingface.co/datasets/py97/UTKFace-Cropped/blob/main/UTKFace.tar.gz).
2. Descomprimirlo en la carpeta del proyecto, junto al cuaderno (`tar -xzf UTKFace.tar.gz`; en Windows 10/11 el comando `tar` viene incluido, o con 7-Zip).
3. Comprobar que queda una carpeta `UTKFace/` con los `.jpg` **directamente dentro** (sin subcarpetas). Si se descomprime en otro sitio, cambiar `UTK_DIR` en la celda de configuración del Proyecto 2.

Cada imagen se lee una sola vez y se guardan dos versiones: gris a 64×64 para A y B, y RGB a 128×128 para C. El resultado se guarda en `cache/`, así que las siguientes ejecuciones cargan el dataset al instante.

![Distribución del dataset](results/distribucion_utkface.png)

El dataset está desequilibrado: la mayoría de las caras tienen entre 20 y 40 años, *White* tiene unas 10 000 caras frente a menos de 2 000 de *Others*, y los menores de 18 son una minoría (634 de las 3 556 caras del test).

### Esquema de validación y métricas

Para que la comparativa sea justa, **todos los métodos usan exactamente las mismas imágenes en cada fase**. Los conjuntos se definen una sola vez y las secciones A, B, C y D solo los leen:

| Conjunto | Caras | Uso |
|---|---|---|
| Test fijo (`IDX_EVAL`) | 3 556 (15 %) | Evaluación final de A, B, C **y DeepFace**; no se usa hasta el final |
| k-fold (`FOLDS`) | 6 000 del 85 % restante | Los mismos 5 folds estratificados para A, B y C, para elegir la configuración (media ± desviación) |
| Entrenamiento final (`IDX_FINAL`) | 20 149 (el 85 % restante) | Modelos finales de A, B y C |

B y C apartan un 10 % de su conjunto de entrenamiento para el *early stopping*. A entrena exactamente con el mismo 90 %, así que los tres aprenden de las mismas imágenes. El k-fold usa 6 000 caras porque el SVM con kernel RBF escala con el cuadrado del número de muestras: con todas, el k-fold de A tardaría horas.

La estratificación combina género × etnia × menor/adulto, para que cada fold tenga proporciones parecidas en lo que más le importa al portero.

**Métricas:** accuracy de género, accuracy y F1-macro de etnia (el F1-macro penaliza ignorar las etnias minoritarias), MAE de la edad en años y accuracy de *mayor/menor de edad* (umbral de 18 años), que es la decisión real del portero.

### Entrenar o cargar los modelos

Dos diccionarios de la configuración deciden qué hacen las celdas de A, B y C:

```python
RUN_KFOLD   = {"A": False, "B": False, "C": False}   # True = repetir el k-fold (lento)
TRAIN_FINAL = {"A": False, "B": False, "C": False}   # True = entrenar y guardar; False = cargar el modelo guardado
```

Con todo a `False`, tras reiniciar el kernel basta con ejecutar las celdas en orden: se cargan los modelos de `modelos_entrenados/` y se evalúan sin reentrenar nada. Al entrenar B y C se guarda también su historial, así que sus curvas de aprendizaje se vuelven a dibujar al cargarlos.

### Resultados y cómo regenerarlos

El cuaderno guarda en `results/` todo lo que usa este README (ver [Estructura de la carpeta](#estructura-de-la-carpeta)). En particular, `results/metricas.md` reúne todas las tablas en Markdown, listas para pegar: k-fold, test, errores que importan al portero (menores tomados por adultos, cambios de género), acierto por etnia y simulación.

Para regenerarlo todo:

1. Ejecutar las secciones 1 a 3b.
2. Ejecutar las celdas de A, B y C con `RUN_KFOLD` a `True` para el k-fold. Con `TRAIN_FINAL` a `False` solo cargan y evalúan el modelo final.
3. Ejecutar D. DeepFace tarda casi una hora la primera vez y luego lee su caché.
4. Ejecutar E con `MEASURE_LATENCY = True` una vez. Después, E funciona sola tras las secciones 1 a 3b: recalcula todo a partir de las predicciones guardadas.
5. Opcional: la simulación del portero añade su resumen a `metricas.md`.

### A. Características clásicas + SVM / KNN

**Qué es.** El enfoque clásico de la práctica: se describe la cara con características diseñadas a mano y se clasifica con modelos de scikit-learn. Se extraen tres tipos de características de la imagen en gris de 64×64:
- **pixels:** la imagen como vector, reducida con PCA a 150 componentes (*eigenfaces*).
- **HOG** (9 orientaciones, celdas de 8×8): forma, bordes y arrugas, útil para la edad.
- **LBP** uniforme (8 vecinos, radio 1) en una rejilla de 8×8 celdas: textura de la piel.

Cada combinación se estandariza, se reduce con PCA y se entrena **un modelo independiente por tarea**: un SVC (`class_weight="balanced"`) para el género, otro para la etnia y un **SVR para la edad** (regresión, así el umbral de 18 años se aplica después). Los tres modelos comparten las características de entrada, pero no aprenden nada en común.

**k-fold** (5 folds sobre las mismas 6 000 caras que B y C):

| Configuración | Género acc. | Etnia acc. | Etnia F1 | MAE edad | Adulto acc. | Tiempo k-fold |
|---|---|---|---|---|---|---|
| pixels + KNN | 0.732 ± 0.016 | 0.515 ± 0.008 | 0.353 ± 0.012 | 12.77 ± 0.31 | 0.868 ± 0.006 | 44 s |
| pixels + SVM | 0.851 ± 0.010 | 0.689 ± 0.013 | **0.604 ± 0.013** | 10.07 ± 0.27 | 0.896 ± 0.011 | 89 s |
| HOG + SVM | 0.856 ± 0.007 | 0.692 ± 0.015 | 0.572 ± 0.015 | 8.88 ± 0.20 | 0.905 ± 0.005 | 219 s |
| LBP + SVM | 0.817 ± 0.010 | 0.628 ± 0.018 | 0.509 ± 0.021 | 9.63 ± 0.20 | 0.886 ± 0.009 | 164 s |
| **HOG + LBP + SVM** | **0.872 ± 0.008** | **0.719 ± 0.013** | **0.604 ± 0.016** | **8.19 ± 0.20** | **0.910 ± 0.006** | 387 s |

- **El SVM supera claramente al KNN** con las mismas *eigenfaces*: +12 puntos en género, +17 en etnia y 2,7 años menos de error en la edad.
- **HOG es mejor que LBP** en todo, y la combinación HOG + LBP es la mejor en todas las métricas (empata en F1 de etnia con las *eigenfaces*): las dos describen cosas distintas (forma y textura) y se complementan. Se elige como configuración final.
- **Las desviaciones son pequeñas** (0,02 o menos en casi todo), así que las diferencias entre configuraciones son fiables.

**Resultado en el test** (HOG + LBP + SVM): género 0,893 · etnia 0,753 (F1 0,651) · MAE 7,83 años · adulto 0,926. El modelo final evaluado se entrenó con una submuestra de 12 000 caras, porque el SVM con kernel RBF escala con el cuadrado del número de muestras; con `TRAIN_FINAL["A"] = True` se entrena con el mismo conjunto que B y C.

![Matrices de confusión de A](results/confusion_A.png)

La accuracy de mayor/menor de edad es engañosa: el 82 % del test son adultos. De los 634 menores del test, el modelo deja pasar a 215 (un 34 %), mientras que solo rechaza a 49 de los 2 922 adultos. La etnia *Others* es la peor con diferencia: solo acierta 33 de 254, y la mayoría las clasifica como *White*.

### B. Características clásicas + red densa (MLP)

**Qué es.** Las mismas características HOG + LBP que A, pero en lugar de tres modelos separados, **una sola red neuronal densa (MLP, perceptrón multicapa) con tres salidas**: un modelo *multitarea*.

![Flujo de datos de B](results/flujo_B_mlp.png)

**Cómo funcionan las tres salidas ("cabezas").** La red tiene dos partes:
- Un **tronco compartido**: dos capas ocultas de 512 y 256 neuronas (ReLU, *BatchNorm* y *dropout* de 0,3) que transforman las características de la cara en un vector de 256 valores.
- Tres **cabezas** conectadas a ese mismo vector, una por tarea: una neurona sigmoide para el género (probabilidad de mujer), una *softmax* de 5 neuronas para la etnia y una neurona lineal para la edad en años. El sesgo inicial de la edad es la edad media del dataset; si no, la salida empieza en 0 años y tarda mucho en converger.

No se elige ninguna cabeza: en cada pasada por la red se calculan las tres a la vez, y cada salida se empareja con su etiqueta y su pérdida por el nombre (`"gender"`, `"race"`, `"age"`). Al entrenar se minimiza la **suma ponderada de las tres pérdidas**: entropía cruzada binaria (género), entropía cruzada categórica (etnia) y Huber (edad, con peso 0,1 porque está en años y si no dominaría la suma). Cada cabeza solo aprende de su propia pérdida, pero el tronco recibe los gradientes de las tres, así que aprende características útiles para todas a la vez. A diferencia de A, una sola pasada da los tres resultados.

Resto del entrenamiento:
- La estandarización y la PCA (95 % de la varianza) se ajustan **solo con las imágenes de entrenamiento de cada fold**, para no filtrar información de validación.
- Adam (lr 1e-3), hasta 60 épocas con *early stopping* (paciencia 8) sobre un 10 % de validación interna.

**k-fold** (las mismas 6 000 caras): género 0,854 ± 0,006 · etnia 0,676 ± 0,018 (F1 0,573 ± 0,015) · MAE 8,80 ± 0,65 · adulto 0,894 ± 0,012 · 199 s.

**Resultado en el test:** género 0,875 · etnia 0,734 (F1 0,628) · MAE 7,72 años · adulto 0,931.

![Curvas de aprendizaje de B](results/curvas_B.png)

La red **sobreajusta muy pronto**: a partir de la época 2 la accuracy de entrenamiento sigue subiendo (hasta 0,97 en género y 0,94 en etnia) mientras la de validación se queda plana en 0,87 y 0,73. El *early stopping* corta el entrenamiento tras 11 épocas y recupera los mejores pesos. El límite parece estar en las características HOG + LBP, no en el clasificador: con todos los datos, B queda a la altura de A.

![Matrices de confusión de B](results/confusion_B.png)

### C. CNN con *transfer learning* (MobileNetV2)

**Qué es.** Una red convolucional que **aprende sus propias características** directamente de la imagen en color de 128×128, en lugar de usar HOG y LBP. Se parte de MobileNetV2, una red ligera pensada para móviles y preentrenada con ImageNet (1,2 millones de fotos de objetos), y se adapta a las caras (*transfer learning*): sus primeras capas ya saben detectar bordes, texturas y formas, y solo hay que enseñarle a usarlas para la edad, el género y la etnia. Encima de la base va el mismo esquema multitarea que B: un tronco y **las mismas tres cabezas y pérdidas**.

![Flujo de datos de C](results/flujo_C_cnn.png)

- **Base:** MobileNetV2 sin su capa de clasificación (salida de 4×4×1280), seguida de *global average pooling*, *dropout* de 0,3, una capa densa de 256 y las tres cabezas.
- **Fase 1 (8 épocas):** la base congelada; solo se entrenan las capas finales, con Adam (lr 1e-3).
- **Fase 2 (8 épocas, *fine-tuning*):** se descongelan las 40 últimas capas de la base y se entrena con una tasa de aprendizaje 100 veces menor (1e-5). Las *BatchNorm* de la base siempre trabajan en modo inferencia.
- ***Data augmentation*** (solo al entrenar): volteo horizontal, rotación de ±18°, zoom de ±10 % y brillo de ±15 %. La rotación y el zoom se hacen con una capa propia (`TorchAffineAug`) sobre `torch.grid_sample` en la GPU, porque las capas `RandomRotation` y `RandomZoom` de Keras son unas 10 veces más lentas con el motor de PyTorch (con ellas, cada paso tardaba ~900 ms; con la capa propia, ~160 ms).
- Las imágenes se sirven por lotes desde la caché con un `PyDataset`, sin copiar el array entero en cada fold.

Cada entrenamiento con todos los datos tarda unos 11 minutos (~47 s por época en la RTX 4060).

**k-fold** (las mismas 6 000 caras): género 0,809 ± 0,019 · etnia 0,636 ± 0,021 (F1 0,522 ± 0,019) · MAE 9,62 ± 0,30 · adulto 0,884 ± 0,008 · 1 017 s.

**Resultado en el test** (entrenado con las 20 149 caras): género 0,877 · etnia 0,730 (F1 0,607) · **MAE 7,55 años** · **adulto 0,934**.

![Curvas de aprendizaje de C](results/curvas_C.png)

La línea punteada marca el inicio del *fine-tuning*. Al descongelar la base, las métricas empeoran de golpe durante una época (la base empieza a cambiar) y después mejoran por encima de la fase 1: la MAE de validación baja de 8,1 a 7,5 años y la accuracy de etnia sube de 0,67 a 0,73. Al contrario que en B, la validación sigue mejorando en la última época, así que con más épocas de *fine-tuning* probablemente mejoraría algo más.

![Matrices de confusión de C](results/confusion_C.png)

### D. Comparación con `DeepFace.analyze`

**Qué es.** La función `analyze` de la librería DeepFace, preentrenada y sin ajustar a UTKFace. A diferencia de B y C, usa **una red convolucional distinta para cada atributo** (edad, género y etnia), cada una con entrada RGB de 224×224, así que analizar una cara supone tres pasadas por tres redes grandes.

Se evalúa sobre **el mismo test fijo que A, B y C** (3 556 caras). Va imagen a imagen (~0,9 s por cara, casi una hora para todo el test), así que sus predicciones se guardan en `cache/` y solo se calculan una vez. Como las caras ya vienen recortadas se usa `detector_backend="skip"`. DeepFace distingue 6 etnias y UTKFace 5: *middle eastern* y *latino hispanic* se agrupan como **Others**. Es una decisión discutible, porque *Others* en UTKFace es una clase muy heterogénea, pero es la única que no fuerza a esas caras en una etnia concreta.

**Resultado en el test:** género 0,791 · etnia 0,744 (F1 **0,679**) · MAE 12,66 años · adulto 0,822.

![Matrices de confusión de DeepFace](results/confusion_D.png)

- **Como portero no sirve:** toma por adultos a **633 de los 634 menores** del test. Su accuracy de 0,822 en mayor/menor de edad es prácticamente la proporción de adultos del test (82 %), y su error de edad (12,7 años) es el peor con diferencia.
- **Tiende a ver hombres:** confunde con hombres al 40 % de las mujeres (680 de 1 698), frente a solo el 3 % de hombres confundidos con mujeres.
- **Es el mejor en F1 de etnia** (0,679): reparte mejor las predicciones entre las clases minoritarias, aunque su accuracy de etnia es parecida a la de los demás.

### E. Comparativa final

Todos los métodos se comparan con **las mismas imágenes**: los mismos 5 folds de 6 000 caras en el k-fold, y las mismas 3 556 caras en el test. Todos parten del mismo recorte de UTKFace de 200×200 y cada uno lo reduce a la entrada que necesita. Las tablas completas están en `results/metricas.md`.

| Método | Entrada | Características | Modelo | Redes o modelos por cara |
|---|---|---|---|---|
| A | gris 64×64 | HOG + LBP (a mano) | 2 SVC + 1 SVR | 3 independientes |
| B | gris 64×64 | HOG + LBP (a mano) | MLP con 3 cabezas | 1 (multitarea) |
| C | RGB 128×128 | aprendidas por la red | MobileNetV2 + 3 cabezas | 1 (multitarea) |
| D | RGB 224×224 | aprendidas por la red | DeepFace, sin ajustar | 3 independientes |

**No hace falta volver a ejecutar los modelos:** cada método guarda sus predicciones del test al evaluarse y la tabla se recalcula a partir de ellas, así que basta con las secciones 1 a 3b. **Tiempo por imagen:** se mide igual para los cuatro, imagen a imagen sobre las mismas 50 caras, desde la imagen ya leída hasta la predicción, incluido el preprocesado (en A y B, la extracción de HOG + LBP), que es lo que cuenta para la webcam.

**Test (3 556 caras):**

| Método | Género acc. | Etnia acc. | Etnia F1 | MAE edad | Adulto acc. | ms por imagen |
|---|---|---|---|---|---|---|
| A · HOG + LBP + SVM | **0.893** | **0.753** | 0.651 | 7.83 | 0.926 | 61 |
| B · HOG + LBP + MLP | 0.875 | 0.734 | 0.628 | 7.72 | 0.931 | **36** |
| C · CNN MobileNetV2 | 0.877 | 0.730 | 0.607 | **7.55** | **0.934** | 135 |
| D · DeepFace.analyze | 0.791 | 0.744 | **0.679** | 12.66 | 0.822 | 922 |

![Comparativa en test](results/comparativa.png)

**Errores que importan al portero** (solo por la edad y el género estimados, sin las reglas):

| Método | Menores tomados por adultos | Adultos tomados por menores | Mujeres tomadas por hombres | Hombres tomados por mujeres |
|---|---|---|---|---|
| A | 215 de 634 (34 %) | 49 de 2 922 (2 %) | 194 de 1 698 (11 %) | 186 de 1 858 (10 %) |
| B | **191 de 634 (30 %)** | 54 de 2 922 (2 %) | 229 de 1 698 (13 %) | 216 de 1 858 (12 %) |
| C | 199 de 634 (31 %) | **37 de 2 922 (1 %)** | 228 de 1 698 (13 %) | 209 de 1 858 (11 %) |
| D | 633 de 634 (100 %) | 0 de 2 922 (0 %) | 680 de 1 698 (40 %) | 64 de 1 858 (3 %) |

**Acierto por etnia:**

| Método | White | Black | Asian | Indian | Others |
|---|---|---|---|---|---|
| A | **88 %** | **82 %** | 68 % | **68 %** | 13 % |
| B | 86 % | 75 % | 71 % | **68 %** | 12 % |
| C | **88 %** | 73 % | 67 % | 67 % | 6 % |
| D | 81 % | 80 % | **91 %** | 50 % | **44 %** |

**Análisis:**
- **Con pocos datos gana el método clásico; con más, los tres propios quedan muy cerca.** En el k-fold, con unas 4 300 caras de entrenamiento por fold, A saca 2 puntos a B y 6 a C en género, y C es el peor en todo. Con el entrenamiento final (12 000 caras A, unas 18 000 B y C), las diferencias se reducen a unos 2 puntos de accuracy en género y etnia (4 en el F1 de etnia), a favor de A. El que más mejora con los datos es C: +7 puntos en género y 2,1 años menos de error en la edad. Las redes, y sobre todo la CNN, que aprende sus propias características, necesitan más ejemplos que un SVM sobre características hechas a mano.
- **Multitarea frente a un modelo por tarea.** B y C resuelven las tres tareas con una sola red y quedan cerca de A, que usa tres modelos independientes: algo por detrás en género y etnia, y por delante en la edad. Compartir el tronco apenas cuesta precisión y permite obtener los tres resultados en una sola pasada.
- **Para el portero, la métrica clave es la edad.** C tiene el menor error de edad (7,55 años) y la mejor accuracy de mayor/menor de edad, y es el que menos adultos rechaza por error (37 de 2 922). B deja pasar a algún menor menos. **El punto débil común son los menores:** los tres propios dejan pasar a un 30-34 %, porque la edad cerca de los 18 años es la más difícil de estimar y la mayoría de los menores de UTKFace son niños pequeños, no adolescentes.
- **Etnia.** Los tres modelos propios aciertan bien las etnias mayoritarias (*White*, *Black*) y fallan casi siempre en *Others* (6-13 %), una clase pequeña y muy heterogénea (A, por ejemplo, la confunde sobre todo con *White*). DeepFace reparte mejor (mejor F1, el mejor en *Asian* y *Others*), en parte porque dos de sus seis etnias se agrupan en *Others*, pero falla más en *Indian*.
- **DeepFace.** Los modelos entrenados con UTKFace lo superan en todo salvo en la etnia, sobre todo en la edad. Parte de la ventaja viene de que se han entrenado y evaluado con el mismo tipo de imágenes (los mismos recortes de UTKFace); con caras de otra fuente la diferencia probablemente sería menor. Aun así, sus errores sistemáticos (ningún menor y el 40 % de las mujeres como hombres) apuntan a sesgos del propio modelo.
- **Tiempos.** B es el más rápido (36 ms): la PCA reduce mucho las características y la red densa es pequeña. A tarda casi el doble (61 ms), probablemente porque el SVM con kernel RBF compara cada cara con miles de vectores soporte en cada una de sus tres tareas. C tarda 135 ms al predecir imagen a imagen, sin aprovechar los lotes de la GPU, pero en el portero solo se predice cada 2 fotogramas, así que va de sobra. DeepFace, con sus tres redes de 224×224, tarda casi un segundo por cara (unas 7 veces más que C).
- **Elección para el portero: C.** Tiene el menor error de edad, la mejor decisión de mayor/menor de edad y el menor número de adultos rechazados; trabaja directamente con la imagen en color, sin extraer características a mano, y es lo bastante rápido para la webcam.

### F. Programa portero

El programa final usa la webcam y el modelo que se le pase en la celda de ejecución: `run_portero(partial(predict_cnn, model_C))` para C, o `partial(predict_classic, model_A)` / `partial(predict_classic, model_B)` para A o B. El código está repartido en celdas: las **reglas** (la única que hay que editar para cambiar el comportamiento del portero), el **motor** (configuración, escena y bucle de la webcam), una celda para **comprobar las coordenadas del fondo**, la de **ejecución** y la de **simulación**.

1. **Escena.** Lo que se ve no es la webcam, sino una imagen de fondo de `portero/fondo/` (`BACKGROUND_FILE`; si es `None`, la primera que haya), escalada a 720 px de alto. Sobre ella:
   - **La cara de la persona se pega encima de la del chico que quiere entrar**, en directo, así que sigue sus gestos. Se recorta por su contorno (el óvalo de la cara de MediaPipe) con los bordes difuminados y se alinea con los ojos horizontales. Se prioriza que la cara se vea **entera** frente a que encaje con la forma de la cara del fondo: el recorte se ajusta en cada fotograma al contorno (con un margen), así que nunca corta la barbilla ni los lados aunque se incline la cabeza, y se pega un 20 % más grande que la cara del fondo (`FACE_SCALE = 1.2`). Con un recorte de tamaño fijo, medido sobre el modelo de cara de referencia de MediaPipe, se perdía la barbilla: solo cabía el 75 % del contorno. Para que no desentone con la escena nocturna, su color medio se acerca al de la zona donde se pega (`COLOR_MATCH = 0.5`: a medio camino entre el color original y el del fondo).
   - **La webcam se ve en pequeño** abajo a la izquierda, con el recuadro de la cara y el recorte que ve el modelo, para saber dónde ponerse.
2. **Coordenadas fijas.** La posición de la cara a sustituir (`FACE_TARGET`: centro y alto; la pegada mide `FACE_SCALE` veces ese alto), la zona de la imagen cuando la persona pasa (`ACCEPTED_BOX`) y el tamaño de la imagen cuando no pasa (`REJECTED_SCALE`) se indican en coordenadas relativas al fondo (de 0 a 1), así que no dependen de su resolución. Se miden una vez por fondo y la celda de comprobación dibuja las tres zonas encima para ajustarlas. Se eligieron fijas en vez de detectar la cara del fondo porque en la foto las dos caras están de perfil, la detección automática falla con perfiles y además habría que adivinar cuál de las dos sustituir.
3. **Alineado para el modelo.** Aparte del recorte que se pega, el modelo recibe la cara girada para que los ojos queden horizontales y recortada en un cuadrado de 3,2 veces la distancia entre los ojos, con los ojos al 42 % de la altura (`CROP_SCALE`, `EYE_Y`). Así se parece a las caras de UTKFace, y esto es clave: si el recorte en vivo es distinto al del entrenamiento, el modelo falla mucho más.
4. **Veredicto fijo**, en tres fases:
   - *Esperando*: el fondo tal cual, con el texto *Acércate a la puerta...*.
   - *Analizando* durante 2 segundos, con la cara ya pegada y una barra de progreso: se predice cada 2 fotogramas (como mínimo 8 predicciones) y se combinan con la mediana de la edad y la clase más votada de género y etnia.
   - *Veredicto*: se muestra y se **mantiene** hasta que la persona sale del plano durante más de 1 segundo; entonces se reinicia para la siguiente. Con la tecla `r` se repite el análisis.
5. **Reglas.** `REGLAS_PORTERO` es una lista de tuplas `(condición, motivo, carpeta)` que se comprueban en orden. La condición recibe la edad (años), el género (`"Hombre"`/`"Mujer"`) y la etnia (`"White"`, `"Black"`...). `decision_portero()` devuelve `(True, "")` si la persona pasa o `(False, motivo)` con el motivo de la primera regla que se cumple.
6. **Imágenes del veredicto:**
   - **Si pasa:** `VERDICT_IMAGES` imágenes de `portero/aceptado/`, colocadas dentro de `ACCEPTED_BOX`, sobre el cuerpo del portero.
   - **Si no pasa:** **una** imagen elegida al azar de `portero/rechazado/<carpeta>/` (la carpeta indicada en la regla; varias reglas pueden compartirla), **completa y centrada sobre la cara** de la persona, con `REJECTED_SCALE` (2,2) veces el alto de la cara. Si no cabe en la escena se reduce, y se desplaza lo justo para no salirse. Si la carpeta de un motivo está vacía o no existe, se usan las genéricas de `portero/rechazado/`.
   - Las imágenes se eligen una sola vez por veredicto, así que no cambian mientras dura. Se admiten PNG (con transparencia; las partes transparentes dejan ver la cara), JPG/JFIF, WEBP y BMP.
7. **Texto ajustado a la escena.** Arriba se escribe "PASA" o "NO PASA" en grande, debajo el motivo y luego la edad, el género y la etnia estimados. Los motivos pueden ser largos, así que cada texto se parte en líneas por palabras y, si aun así ocupa más de 3 líneas (`MAX_TEXT_LINES`), se reduce la letra hasta un mínimo (`MIN_TEXT_SIZE`); cada línea se coloca según lo que ocupa la anterior. Lo mismo se aplica a la línea de datos reales de la simulación. Este ajuste es propio del portero: los memes siguen usando el texto de las utilidades comunes.

<!-- Añadir aquí un gif de demostración, p. ej. ![Portero](results/portero.gif) -->

### Simulación con caras del dataset

![Simulación del portero](results/simulacion_portero.gif)

Para probar el portero sin tener delante a gente de todas las edades, la última celda hace un **pase de diapositivas con caras del test de UTKFace** en la misma escena que la webcam (fondo, cara pegada y veredicto). Avanza sola cada 4 segundos (`SLIDE_SECONDS`), con espacio o `n` pasa a la siguiente y con `q` termina.

- **Qué caras:** una mezcla elegida al azar dentro de cada grupo de edad real (`SLIDE_GROUPS`): 8 de **14 a 22 años**, que es donde el portero se la juega por estar alrededor del umbral de edad; 5 de **70 años o más**, y 7 del resto. Al azar sin más casi todas serían adultos claros.
- **Cómo se procesan:** las caras de UTKFace ya vienen alineadas, así que se pasan directamente al modelo. Para pegarlas en la escena se recortan por su contorno con MediaPipe (añadiéndoles un margen, porque la cara llena toda la imagen) y, si no la detecta, con una elipse.
- **Cara original:** en la esquina inferior izquierda se muestra la foto original del dataset, con la etiqueta *Original*, para verla aunque la imagen de rechazo tape la cara pegada.
- **Veredicto real frente a predicho:** cada diapositiva muestra arriba el veredicto con lo que predice el modelo y abajo, junto al número de diapositiva, el que daría el portero con la edad, el género y la etnia **reales**, marcado como ACIERTO o FALLO. Las reglas que usan azar sortean con la misma semilla en los dos casos, para que la comparación sea justa.
- **Resumen:** al terminar indica cuántos veredictos coinciden con los reales y cuántos menores reales deja pasar el portero, y lo guarda en `results/simulacion.csv` y `results/metricas.md`. El estado del azar se restaura al terminar, así que la simulación no afecta al portero en vivo.

**Resultado** (23 caras del test, con el modelo C): el veredicto coincide con el que daría el portero con los datos reales en **12 de 20** caras (60 %), y deja pasar a **1 de los 5** menores reales. Los fallos vienen de la estimación de la edad y el género, y de que algunas reglas usan umbrales y azar: un pequeño error de edad cerca de un umbral basta para cambiar el veredicto.


------

## Referencias

- [Guía de la Práctica 5](https://github.com/otsedom/otsedom.github.io/tree/main/VC/P5)
- [UTKFace](https://susanqq.github.io/UTKFace/) · [copia en Hugging Face](https://huggingface.co/datasets/py97/UTKFace-Cropped)
- [DeepFace](https://github.com/serengil/deepface)
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
- [MediaPipe Gesture Recognizer](https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer)
- [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)
- [Keras 3 con motor PyTorch](https://keras.io/getting_started/)
- [scikit-learn](https://scikit-learn.org/) · [scikit-image (HOG y LBP)](https://scikit-image.org/)
