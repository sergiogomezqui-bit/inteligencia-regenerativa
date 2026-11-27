# Entregable — Generación de Imágenes con Modelos de Difusión

**UNIVERSIDAD AUTÓNOMA DE OCCIDENTE — Inteligencia Artificial Generativa 2026-2S**
**Integrantes:** Sergio Gómez — Valeria Franco
**Cierre de la entrega:** viernes 27 de noviembre de 2026, 23:59 (Campus Digital, tarea "Evidencias Entregable Generación de Imágenes").

Enunciado: [`Enunciado.pdf`](Enunciado.pdf). Entregables pedidos: códigos en Colab comentados y ejecutados, y el documento del punto 4.

## Contenido

| Punto | Tema | Archivo |
|---|---|---|
| 1a | Difusión con MNIST (reemplazo de Fashion MNIST) + métricas FID, KID, Inception Score y clasificador | `Punto1a_Difusion_MNIST.ipynb` |
| 1b | Difusión con CIFAR-10 (imágenes a color) + métricas | `Punto1b_Difusion_CIFAR10.ipynb` |
| 2 | Réplica del ejercicio de Oxford Flowers (capítulo 17 de *Deep Learning with Python*, 3.ª edición) | `Punto2_Difusion_Oxford_Flowers.ipynb` |
| 3 | Componentes de Stable Diffusion: espacio latente 64x64 frente a píxeles 512x512 y proceso de generación | `Punto3_Stable_Diffusion_Componentes.ipynb` |
| 4 | Documento: arquitectura de los modelos de generación de video actuales | `Punto4_Arquitectura_Generacion_Video.docx` |

Los notebooks de esta carpeta ya incluyen las salidas de la ejecución en Colab (GPU T4) y las conclusiones con los resultados obtenidos.

## Cómo ejecutarlos de nuevo

Abrir cada notebook en Colab con el botón del encabezado, elegir *Entorno de ejecución → Cambiar tipo de entorno → GPU T4* y *Ejecutar todo*.
Los de los puntos 1 y 2 tienen la variable `RAPIDO = False`; con `True` hacen una prueba corta para depurar. El Punto 3 descarga Stable Diffusion v1.5 (unos 4 GB) y necesita GPU.

## Qué subir al Campus (máximo 5 archivos, 100 MB)

1. `Punto1a_Difusion_MNIST.ipynb`
2. `Punto1b_Difusion_CIFAR10.ipynb`
3. `Punto2_Difusion_Oxford_Flowers.ipynb`
4. `Punto3_Stable_Diffusion_Componentes.ipynb`
5. `Punto4_Arquitectura_Generacion_Video.docx`
