# Entregable — Generación de Imágenes con Modelos de Difusión

**UNIVERSIDAD AUTÓNOMA DE OCCIDENTE — Inteligencia Artificial Generativa 2026-2S**
**Integrantes:** Sergio Gómez — Valeria Franco
**Cierre de la entrega:** viernes 27 de noviembre de 2026, 23:59 (Campus Digital, tarea "Evidencias Entregable Generación de Imágenes").

Enunciado: [`Enunciado.pdf`](Enunciado.pdf). Entregables pedidos: códigos en Colab comentados, documento del punto 4 y sustentación o video (por definir).

## Reparto

| Punto | Tema | Responsable | Estado |
|---|---|---|---|
| 1a | Difusión con MNIST + métricas | Sergio | notebook `Punto1a_Difusion_MNIST.ipynb` |
| 1b | Difusión con CIFAR-10 (color) + métricas | Sergio | notebook `Punto1b_Difusion_CIFAR10.ipynb` |
| 2 | Oxford Flowers (capítulo 17 del libro) | Sergio | notebook `Punto2_Difusion_Oxford_Flowers.ipynb` |
| 3 | Visualizar los componentes de Stable Diffusion (espacio latente 64×64 frente a píxeles 512×512 y proceso de generación) | Valeria | pendiente |
| 4 | Documento: arquitectura de los modelos de generación de video actuales | Valeria | pendiente |

## Para el Punto 3 (Valeria)

El código base que dio el profesor está en el campus, carpeta **"Codigos Generación Imágenes"**: `POC_Stable_Diffusion_GEN_AI_2026_2S.ipynb` (componentes de
Stable Diffusion) y `POC_Text2Image_GEN_AI_2026_2S.ipynb` (texto a imagen). Lo que pide el enunciado:

1. Usar `diffusers` (Hugging Face) o `keras_hub` y extraer los tensores de cada componente (codificador de texto, U-Net, VAE).
2. Visualizar los tensores en el **espacio latente (64×64)** frente a las dimensiones en **espacio de píxeles (512×512)**.
3. Visualizar el **proceso de generación** (la imagen en distintos pasos de eliminación de ruido).

## Para el Punto 4 (Valeria)

Documento (Word o PDF) que explique con el mayor detalle posible la **arquitectura de los modelos de generación de video actuales**. Sugerencia de estructura:
modelos de difusión de video (extensión de la U-Net con capas temporales), difusión en espacio latente con VAE 3D, *Diffusion Transformers* (DiT) con parches espacio-temporales,
condicionamiento con texto, y ejemplos como Sora, Veo, Stable Video Diffusion y Wan. Citar las fuentes.

## Cómo se ejecutan los notebooks

Abrir cada uno en Colab con el botón del encabezado, elegir *Entorno de ejecución → Cambiar tipo de entorno → GPU T4* y *Ejecutar todo*.
Todos tienen la variable `RAPIDO = False`; con `True` hacen una prueba corta para depurar.
