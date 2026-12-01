"""Prueba de especificidad: ¿un modelo entrenado solo con E. coli marca colonias de otras especies?

    python -m colonias.especificidad configs/experiments/agar_ecoli.yaml
    python -m colonias.especificidad configs/experiments/agar_ecoli.yaml --pesos pesos/yolov8m_agar_ecoli.pt

Placas (ninguna se usó para entrenar):
* «E. coli (test, referencia)»: el test del dataset del experimento (agar_subdataset_ecoli_v1).
* El resto: las placas de agar_subdataset_v1 que no son solo de E. coli, agrupadas según las especies
  de sus etiquetas (S. aureus, P. aeruginosa y las mezclas). Las de solo E. coli se excluyen porque
  son las del dataset de entrenamiento.

Cada placa se predice con conf 0,5 y NMS 0,45; cada caja se empareja con a lo sumo una colonia
etiquetada (greedy por IoU, umbral 0,5), así se sabe de qué especie era cada colonia que el modelo
marcó. Por grupo:
* placas_con_detección_%: placas con al menos una caja. En S. aureus / P. aeruginosa lo ideal es 0.
* % <especie> detectadas: colonias de esa especie que el modelo marcó. Para E. coli es la
  sensibilidad; para las otras, la tasa de confusión (lo ideal es 0).
* detecciones_sobre_fondo: cajas que no coinciden con ninguna colonia etiquetada.

Salida: results/especificidad_<corrida>.csv (por grupo) y results/especificidad_<corrida>_placas.csv.
Original: notebook colab_yolov8m_AGAR_ecoli_especificidad.ipynb (Ignacio Silva y Leandro Pereira).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from colonias.data import RAIZ, descargar

ESP = ["E-coli", "P-aeruginosa", "S-aureus"]   # orden de clases de agar_subdataset_v1
NOMBRE = {"E-coli": "E. coli", "P-aeruginosa": "P. aeruginosa", "S-aureus": "S. aureus"}
PRUEBA = "agar_subdataset_v1"


def leer_labels(img: Path) -> np.ndarray:
    lab = img.parent.parent / "labels" / f"{img.stem}.txt"
    filas = [l.split() for l in lab.read_text().splitlines() if len(l.split()) == 5] if lab.exists() else []
    return np.array(filas, dtype=float).reshape(-1, 5)   # clase, x, y, w, h (normalizado)


def grupo(clases: np.ndarray) -> str:
    return " + ".join(NOMBRE[ESP[i]] for i in sorted({int(c) for c in clases})) or "vacía"


def iou_xywh(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre cajas (x, y, w, h normalizadas): matriz len(a) x len(b)."""
    a1, a2 = a[:, None, :2] - a[:, None, 2:] / 2, a[:, None, :2] + a[:, None, 2:] / 2
    b1, b2 = b[None, :, :2] - b[None, :, 2:] / 2, b[None, :, :2] + b[None, :, 2:] / 2
    inter = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None).prod(-1)
    return inter / (a[:, None, 2:].prod(-1) + b[None, :, 2:].prod(-1) - inter + 1e-9)


def emparejar(pred: np.ndarray, gt: np.ndarray, umbral: float = 0.5) -> tuple[np.ndarray, int]:
    """Cada caja predicha se empareja con a lo sumo una colonia (greedy por IoU).
    Devuelve qué colonias se detectaron y cuántas cajas quedaron sobre fondo."""
    hit = np.zeros(len(gt), bool)
    if len(pred) == 0 or len(gt) == 0:
        return hit, len(pred)
    m = iou_xywh(pred, gt)
    usadas = set()
    for k in np.argsort(-m, axis=None):
        i, j = divmod(int(k), len(gt))
        if m[i, j] < umbral:
            break
        if i in usadas or hit[j]:
            continue
        usadas.add(i)
        hit[j] = True
    return hit, len(pred) - len(usadas)


def placas(cfg: dict) -> list[tuple[Path, str]]:
    ref = Path(yaml.safe_load(Path(descargar(cfg["dataset"])).read_text())["path"])
    d = yaml.safe_load(Path(descargar(PRUEBA)).read_text())
    assert list(d["names"]) == ESP, f"cambió el orden de clases de {PRUEBA}: {d['names']}"
    out = [(f, "E. coli (test, referencia)") for f in sorted((ref / "test" / "images").glob("*.jpg"))]
    for f in sorted(Path(d["path"]).glob("*/images/*.jpg")):
        g = grupo(leer_labels(f)[:, 0])
        if g != "E. coli":
            out.append((f, g))
    return out


def evaluar(pesos: Path, lista: list[tuple[Path, str]], conf: float, iou: float, imgsz: int) -> pd.DataFrame:
    from ultralytics import YOLO

    m = YOLO(str(pesos))
    filas = []
    for k in range(0, len(lista), 16):
        lote = lista[k:k + 16]
        for (f, g), r in zip(lote, m.predict([str(f) for f, _ in lote], imgsz=imgsz, conf=conf, iou=iou,
                                             verbose=False)):
            gt = leer_labels(f)
            hit, fondo = emparejar(r.boxes.xywhn.cpu().numpy(), gt[:, 1:])
            fila = {"grupo": g, "imagen": f.name, "detecciones": len(r.boxes), "sobre_fondo": fondo}
            for c, e in enumerate(ESP):
                sel = gt[:, 0] == c
                fila[f"gt_{e}"] = int(sel.sum())
                fila[f"det_{e}"] = int(hit[sel].sum())
            filas.append(fila)
        if (k // 16) % 50 == 0:
            print(f"  {k + len(lote)}/{len(lista)} placas")
    return pd.DataFrame(filas)


def resumir(det: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for g, d in det.groupby("grupo", sort=False):
        fila = {"grupo": g, "placas": len(d), "placas_con_detección_%": 100 * (d.detecciones > 0).mean(),
                "detecciones_por_placa": d.detecciones.mean(), "detecciones_sobre_fondo": int(d.sobre_fondo.sum())}
        for e in ESP:
            n = d[f"gt_{e}"].sum()
            fila[f"% {NOMBRE[e]} detectadas"] = 100 * d[f"det_{e}"].sum() / n if n else np.nan
            fila[f"colonias {NOMBRE[e]}"] = int(n)
        filas.append(fila)
    return pd.DataFrame(filas)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--project", default="runs")
    p.add_argument("--pesos", nargs="+", help="probar estos .pt en lugar de las corridas en runs/")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    ev = cfg.get("evaluacion", {})

    if a.pesos:
        corridas = [(Path(x).stem, Path(x)) for x in a.pesos]
    else:
        corridas = [(d.name, d / "weights" / "best.pt") for d in sorted(Path(a.project).glob(f"{cfg['nombre']}_s*"))
                    if (d / "weights" / "best.pt").exists()]
    if not corridas:
        raise SystemExit("No hay pesos: entrenar primero o pasar --pesos.")

    lista = placas(cfg)
    print(pd.Series([g for _, g in lista]).value_counts().to_string())
    (RAIZ / "results").mkdir(exist_ok=True)
    for nombre, pesos in corridas:
        print(f"\n>>> {nombre}")
        det = evaluar(pesos, lista, ev.get("conf", 0.5), ev.get("iou_nms", 0.45),
                      cfg["entrenamiento"].get("imgsz", 640))
        det.to_csv(RAIZ / "results" / f"especificidad_{nombre}_placas.csv", index=False)
        res = resumir(det)
        res.to_csv(RAIZ / "results" / f"especificidad_{nombre}.csv", index=False)
        print(res.set_index("grupo").round(1).to_string())


if __name__ == "__main__":
    main()
