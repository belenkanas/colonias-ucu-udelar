"""Demo web: cuenta las colonias de una foto con todos los métodos del proyecto, lado a lado.

    python -m colonias.web                 # http://localhost:7860
    python -m colonias.web --share         # además, un link público temporal de Gradio

Métodos:
* Contador de Hough (colonias.hough), sin inteligencia artificial: siempre disponible.
* Cada modelo YOLO que esté en pesos/ (o en la carpeta de COLONIAS_PESOS). Los conocidos se
  muestran con su nombre; cualquier otro .pt aparece con el nombre del archivo.

Los pesos no están en el repo: ver el README.
"""

from __future__ import annotations

import argparse
import functools
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from colonias import hough
from colonias.data import RAIZ

PESOS = Path(os.environ.get("COLONIAS_PESOS", RAIZ / "pesos"))
EJEMPLOS = Path(os.environ.get("COLONIAS_EJEMPLOS", RAIZ / "web" / "ejemplos"))

# nombre de archivo -> (nombre para mostrar, descripción, ¿clasifica especie?)
CONOCIDOS = {
    "best_v8.pt": ("YOLOv8m v8 (Belén)", "COCO → set limpio. El mejor modelo del informe.", True),
    "v8.pt": ("YOLOv8m v8 (receta de Belén)", "COCO → set limpio. Re-entrenado con configs/experiments/v8.yaml, "
              "la configuración del modelo v8 de María Belén Kanas.", True),
    "yolov8m_agar_ecoli.pt": ("YOLOv8m solo E. coli (Ignacio y Leandro)",
                              "Entrenado solo con placas de E. coli de AGAR. No distingue especies: "
                              "todo lo que marca es «E. coli».", False),
}
ESPECIE = {"col": "E. coli", "e-coli": "E. coli", "osa": "P. aeruginosa", "p-aeruginosa": "P. aeruginosa",
           "sau": "S. aureus", "s-aureus": "S. aureus"}
COLOR = {"E. coli": (46, 134, 222), "P. aeruginosa": (230, 126, 34), "S. aureus": (214, 48, 120)}


@dataclass
class Modelo:
    nombre: str
    descripcion: str
    especie: bool
    ruta: Path
    _yolo: object = None

    @property
    def yolo(self):
        if self._yolo is None:
            from ultralytics import YOLO
            self._yolo = YOLO(str(self.ruta))
        return self._yolo


@functools.cache
def modelos() -> list[Modelo]:
    """Los .pt de PESOS (se leen una vez: reiniciar la web para sumar uno nuevo)."""
    out = []
    for p in sorted(PESOS.glob("*.pt")):
        nombre, desc, esp = CONOCIDOS.get(p.name, (p.stem, "", True))
        out.append(Modelo(nombre, desc, esp, p))
    return out


def _grosor(img: np.ndarray) -> int:
    return max(1, round(max(img.shape[:2]) / 500))


def correr_hough(img: np.ndarray, perfil: str) -> tuple[np.ndarray, dict, list]:
    res = hough.contar(img, hough.PERFILES[perfil])
    rgb = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2RGB if x.ndim == 3 else cv2.COLOR_GRAY2RGB)
    out = rgb(hough.dibujar(res))
    pasos = [(rgb(res.etapas["bgr"]), "1 · Placa recortada"),
             (rgb(res.etapas["binaria"]), "2 · Binarizada"),
             (out, f"3 · Círculos de Hough: {res.conteo}")]
    return out, {"metodo": f"Hough, sin IA (perfil {perfil})", "colonias": res.conteo,
                 "especie": "—", "segundos": res.segundos}, pasos


def correr_yolo(m: Modelo, img: np.ndarray, conf: float) -> tuple[np.ndarray, dict]:
    t0 = time.perf_counter()
    r = m.yolo.predict(Image.fromarray(img), imgsz=640, conf=conf, iou=0.45, verbose=False)[0]
    seg = time.perf_counter() - t0
    out = img.copy()
    g = _grosor(out)
    especies = []
    for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy().astype(int), r.boxes.cls.cpu().numpy().astype(int)):
        esp = ESPECIE.get(str(r.names[c]).lower(), str(r.names[c]))
        especies.append(esp)
        cv2.rectangle(out, (x1, y1), (x2, y2), COLOR.get(esp, (0, 200, 0)), g)
    if especies and m.especie:
        nombres, votos = np.unique(especies, return_counts=True)
        voto = f"{nombres[votos.argmax()]} ({votos.max()} de {len(especies)} cajas)"
    elif especies:
        voto = "E. coli (es lo único que conoce)"
    else:
        voto = "—"
    return out, {"metodo": m.nombre, "colonias": len(especies), "especie": voto, "segundos": seg}


def analizar(img: np.ndarray | None, perfil: str, conf: float):
    if img is None:
        return [], "Subí una foto o elegí un ejemplo.", []
    salidas, filas = [], []
    im, f, pasos = correr_hough(img, perfil)
    salidas.append((im, f"{f['metodo']}: {f['colonias']} colonias"))
    filas.append(f)
    for m in modelos():
        im, f = correr_yolo(m, img, conf)
        salidas.append((im, f"{f['metodo']}: {f['colonias']} colonias"))
        filas.append(f)
    tabla = ["| Método | Colonias | Especie de la placa | Tiempo |", "|---|---|---|---|"]
    tabla += [f"| {f['metodo']} | **{f['colonias']}** | {f['especie']} | {f['segundos']:.2f} s |" for f in filas]
    return salidas, "\n".join(tabla), pasos


INTRO = """
# Colonias bacterianas: contar y clasificar desde una foto
Proyecto UCU – UdelaR 2026. Subí la foto de una placa de Petri (o elegí un ejemplo) y comparalos:
el **contador de Hough**, que no usa inteligencia artificial, y los **modelos YOLO** del grupo.
"""

RESULTADOS = """
## Conteo: Hough frente a YOLO en las mismas fotos
Set limpio (`subdataset_v2_v5`), las 31 fotos de test, que ningún método vio al ajustarse. Error de
conteo = |colonias detectadas − cajas anotadas|, promedio por placa.

| Método | Error de conteo | Especie | Necesita |
|---|---|---|---|
| YOLOv8m v8 (Belén) | **0,87** | 77 % | GPU para entrenar |
| YOLOv8m receta v8, re-entrenado 3 veces (promedio ± desvío) | 1,56 ± 0,15 | 66 ± 5 % | GPU para entrenar |
| B · YOLOv8m AGAR → set limpio | 1,13 | 74 % | GPU para entrenar |
| A · YOLOv8m + MLCA, AGAR → set limpio | 1,26 | 81 % | GPU para entrenar |
| C · YOLOv8m + MLCA, COCO → set limpio | 1,42 | 77 % | GPU para entrenar |
| **Hough, sin inteligencia artificial** (ajustado con train + valid) | **1,48** | — | nada: menos de 0,2 s por placa en CPU |

Hough cuenta casi como los detectores (y como el v8 re-entrenado), pero no dice la especie. La receta del v8 re-entrenada da en test un poco menos que el `best_v8.pt` original: con 31 fotos, la semilla pesa mucho.

## Especificidad: un YOLO entrenado solo con *E. coli*
Probado en 6792 placas de AGAR de otras especies, que nunca vio (conf 0,5; IoU ≥ 0,5).

| Placas | Colonias marcadas como *E. coli* | Placas con alguna detección |
|---|---|---|
| *E. coli* (test, referencia) | 94 % | 100 % |
| *P. aeruginosa* | **78 %** | 99 % |
| *S. aureus* | **49 %** | 81 % |

Aprendió «colonia sobre agar», no «*E. coli*»: para distinguir especies hay que entrenar con ejemplos de todas.
"""

CREDITOS = """
## Equipo
Proyecto **«Desarrollo de sistemas de reconocimiento de imágenes, implementados con inteligencia
artificial, para la integración masiva de datos biológicos»**. Iniciación a la investigación,
Centro Hodos (Universidad Católica del Uruguay – Universidad de la República), 2026.

**Dirección:** Dr. Armando Borrero Molina y PhD. Germán Traglia.

| Integrante | Aporte que usa esta demo |
|---|---|
| María Belén Kanas | Modelos YOLOv8 v1 – v8: la receta y la configuración del modelo v8; repositorio del proyecto |
| Alejandro Piccardo | C2f-MLCA en YOLOv8m y modelo en dos etapas v4.2 (resultados de la pestaña «Resultados») |
| Leandro Pereira | Conversor AGAR → Roboflow ([AGAR2Roboflow](https://github.com/leapereira/AGAR2Roboflow)); experimento de especificidad |
| Ignacio Silva | Contador con la transformada de Hough ([trasformadaHough](https://github.com/Tachoviendo/trasformadaHough)); experimento de especificidad; esta demo |
| Emanuel Aristov | Integrante del grupo |
| Joaquín Diaz | Integrante del grupo |

## Métodos
- **Contador de Hough:** réplica de Rehman, A., Saleem, Z., Amjad, J., Shah, S. R. y Siddique, K. (2025).
  *A comparison of bacterial colonies count from Petri dishes utilizing Hough transform and traditional
  manual counting*. [arXiv:2505.20365](https://arxiv.org/abs/2505.20365).
- **YOLOv8:** Ultralytics (Jocher, G., Chaurasia, A. y Qiu, J., 2023), [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0.
- **Receta de entrenamiento del v8:** a partir de Pintavirooj, C. et al. (2026). *Bacterial colony counting
  and classification system based on deep learning model*. Applied Sciences, 16(3), 1313.
- **C2f-MLCA:** Wang, M. et al. (2025). *Colony-YOLO*. Microorganisms, 13(7), 1617; y Wan, D. et al. (2023).
  *Mixed local channel attention for object detection*. Eng. Appl. of Artificial Intelligence, 123.

## Datos
- **Fotos del proyecto (set limpio):** Rodrigues, P. M., Luís, J. y Tavaria, F. K. (2022). *Petri dishes digital
  images dataset of E. coli, S. aureus and P. aeruginosa*. figshare,
  [10.6084/m9.figshare.20109377](https://doi.org/10.6084/m9.figshare.20109377). CC BY 4.0.
  Anotaciones del grupo.
- **AGAR:** Majchrowska, S. et al. (2021). *AGAR a microbial colony dataset for deep learning detection*.
  arXiv:2108.01234; y (2025) Neurocomputing, 630, 129654. CC BY-NC.

Código: [github.com/belenkanas/colonias-ucu-udelar](https://github.com/belenkanas/colonias-ucu-udelar) (MIT).
"""


def ejemplos(sub: str) -> list[list[str]]:
    d = EJEMPLOS / sub
    return [[str(p)] for p in sorted(d.glob("*.jpg"))] if d.exists() else []


def armar():
    import gradio as gr

    ms = modelos()
    with gr.Blocks(title="Colonias UCU – UdelaR") as demo:
        gr.Markdown(INTRO)
        with gr.Tab("Contar colonias"):
            with gr.Row():
                with gr.Column(scale=1):
                    foto = gr.Image(type="numpy", label="Foto de la placa", sources=["upload", "webcam", "clipboard"])
                    perfil = gr.Radio(list(hough.PERFILES), value="limpio", label="Parámetros de Hough",
                                      info="limpio: fotos del proyecto · rodrigues: fotos de alta resolución")
                    conf = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Confianza mínima de YOLO")
                    boton = gr.Button("Contar", variant="primary")
                with gr.Column(scale=2):
                    tabla = gr.Markdown()
                    galeria = gr.Gallery(label="Resultado de cada método", columns=3, height="auto",
                                         object_fit="contain")
                    with gr.Accordion("Cómo cuenta Hough, paso a paso", open=True):
                        gr.Markdown("Recorta la placa → la binariza (CLAHE, realce laplaciano y umbral "
                                    "adaptativo) → busca círculos con la transformada de Hough en el 80 % central.")
                        pasos = gr.Gallery(show_label=False, columns=3, rows=1, height=300, object_fit="contain")
            for sub, titulo in (("limpio", "Placas del proyecto (set limpio)"),
                                ("especificidad", "Placas de AGAR de otras especies (prueba de especificidad)")):
                ex = ejemplos(sub)
                if ex:
                    gr.Examples(ex, inputs=foto, label=titulo)
            boton.click(analizar, [foto, perfil, conf], [galeria, tabla, pasos])
            foto.change(analizar, [foto, perfil, conf], [galeria, tabla, pasos], api_name=False)
            gr.Markdown("**Modelos cargados:** " + ("; ".join(f"{m.nombre} — {m.descripcion}" for m in ms)
                                                     or "ninguno (solo Hough): poner los .pt en pesos/"))
        with gr.Tab("Resultados"):
            gr.Markdown(RESULTADOS)
        with gr.Tab("Créditos"):
            gr.Markdown(CREDITOS)
    return demo


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--share", action="store_true", help="crear un link público temporal")
    a.add_argument("--puerto", type=int, default=7860)
    args = a.parse_args()
    armar().launch(share=args.share, server_port=args.puerto)


if __name__ == "__main__":
    main()
