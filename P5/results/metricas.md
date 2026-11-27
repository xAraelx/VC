# Métricas del Proyecto 2 (generado por el cuaderno, no editar a mano)

Imágenes: 23705 · entrenamiento+validación: 20149 · test: 3556 (634 menores de 18)

## k-fold (los mismos folds para todos)

| Configuración | Género acc. | Etnia acc. | Etnia F1 | MAE edad | Adulto acc. | Folds | Imágenes | Tiempo (s) |
|---|---|---|---|---|---|---|---|---|
| A · pixels + KNN | 0.732 ± 0.016 | 0.515 ± 0.008 | 0.353 ± 0.012 | 12.766 ± 0.311 | 0.868 ± 0.006 | 5 | 6000 | 59 |
| A · pixels + SVM | 0.851 ± 0.010 | 0.689 ± 0.013 | 0.604 ± 0.013 | 10.071 ± 0.269 | 0.896 ± 0.011 | 5 | 6000 | 71 |
| A · hog + SVM | 0.856 ± 0.007 | 0.692 ± 0.015 | 0.572 ± 0.015 | 8.877 ± 0.198 | 0.905 ± 0.005 | 5 | 6000 | 140 |
| A · lbp + SVM | 0.817 ± 0.010 | 0.628 ± 0.018 | 0.509 ± 0.021 | 9.630 ± 0.199 | 0.886 ± 0.009 | 5 | 6000 | 125 |
| A · hog+lbp + SVM | 0.872 ± 0.008 | 0.719 ± 0.013 | 0.604 ± 0.016 | 8.190 ± 0.201 | 0.910 ± 0.006 | 5 | 6000 | 255 |
| B · hog+lbp + MLP | 0.854 ± 0.006 | 0.676 ± 0.018 | 0.573 ± 0.015 | 8.802 ± 0.647 | 0.894 ± 0.012 | 5 | 6000 | 125 |
| C · CNN MobileNetV2 | 0.809 ± 0.019 | 0.636 ± 0.021 | 0.522 ± 0.019 | 9.623 ± 0.295 | 0.884 ± 0.008 | 5 | 6000 | 895 |

## Test (3556 imágenes, las mismas para todos)

| Método | Género acc. | Etnia acc. | Etnia F1 | MAE edad | Adulto acc. | ms por imagen |
|---|---|---|---|---|---|---|
| A · hog+lbp + SVM | 0.893 | 0.753 | 0.651 | 7.829 | 0.926 | 61.485 |
| B · hog+lbp + MLP | 0.875 | 0.734 | 0.628 | 7.721 | 0.931 | 36.111 |
| C · CNN MobileNetV2 | 0.877 | 0.730 | 0.607 | 7.550 | 0.934 | 135.486 |
| D · DeepFace.analyze | 0.791 | 0.744 | 0.679 | 12.663 | 0.822 | 922.126 |

## Errores que importan al portero (test, solo por la edad y el género estimados)

| Método | Menores tomados por adultos | Adultos tomados por menores | Mujeres tomadas por hombres | Hombres tomados por mujeres |
|---|---|---|---|---|
| A · hog+lbp + SVM | 215 de 634 (34%) | 49 de 2922 (2%) | 194 de 1698 (11%) | 186 de 1858 (10%) |
| B · hog+lbp + MLP | 191 de 634 (30%) | 54 de 2922 (2%) | 229 de 1698 (13%) | 216 de 1858 (12%) |
| C · CNN MobileNetV2 | 199 de 634 (31%) | 37 de 2922 (1%) | 228 de 1698 (13%) | 209 de 1858 (11%) |
| D · DeepFace.analyze | 633 de 634 (100%) | 0 de 2922 (0%) | 680 de 1698 (40%) | 64 de 1858 (3%) |

## Acierto por etnia (test)

| Método | White | Black | Asian | Indian | Others |
|---|---|---|---|---|---|
| A · hog+lbp + SVM | 1332 de 1512 (88%) | 557 de 679 (82%) | 352 de 515 (68%) | 403 de 596 (68%) | 33 de 254 (13%) |
| B · hog+lbp + MLP | 1297 de 1512 (86%) | 512 de 679 (75%) | 366 de 515 (71%) | 404 de 596 (68%) | 30 de 254 (12%) |
| C · CNN MobileNetV2 | 1337 de 1512 (88%) | 496 de 679 (73%) | 346 de 515 (67%) | 401 de 596 (67%) | 16 de 254 (6%) |
| D · DeepFace.analyze | 1229 de 1512 (81%) | 540 de 679 (80%) | 469 de 515 (91%) | 296 de 596 (50%) | 112 de 254 (44%) |

## Simulación del portero (23 caras del test)

- Veredicto igual al que daría con los datos reales: 18 de 23 (78%)
- Menores reales que el portero deja pasar: 2 de 7 (29%)
