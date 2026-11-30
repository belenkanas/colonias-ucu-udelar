"""Evalúa el contador de Hough sobre un dataset del proyecto, con la métrica de conteo de los YOLO.

    python -m colonias.evaluar_hough                      # set limpio, perfil "limpio", split test
    python -m colonias.evaluar_hough --ajustar            # rehace la búsqueda de parámetros
    python -m colonias.evaluar_hough --perfil rodrigues   # parámetros originales

Error de conteo = |círculos detectados − cajas anotadas| por foto, promedio sobre el split (igual que
conteo_MAE de colonias.evaluate, sin especie: Hough no clasifica).

--ajustar busca en una grilla de param2, c, min_fill y borde usando SOLO train + valid y reporta la
mejor combinación en test. Con subdataset_v2_v5 da el perfil "limpio" de colonias.hough:
param2 = 14, c = -18, min_fill = 0,7, borde = 0,80 -> 1,48 colonias de error en test (31 fotos).

Salida: results/hough_<dataset>_<perfil>.csv, una fila por foto.
"""

from __future__ import annotations

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from colonias import hough
from colonias.data import RAIZ, descargar

GRILLA = {"param2": [11, 14, 17, 20], "c": [-18, -24, -30], "min_fill": [0.5, 0.7], "borde": [0.80, 0.88]}


def fotos(raiz: Path, splits: list[str]) -> list[tuple[Path, int]]:
    out = []
    for s in splits:
        for f in sorted((raiz / s / "images").iterdir()):
            lab = raiz / s / "labels" / f"{f.stem}.txt"
            n = sum(1 for l in lab.read_text().splitlines() if len(l.split()) == 5) if lab.exists() else 0
            out.append((f, n))
    return out


def errores(p: hough.HoughParams, data: list[tuple[Path, int]]) -> list[int]:
    return [hough.contar(f, p).conteo - n for f, n in data]


def _mae(args) -> float:
    p, data = args
    return float(np.mean(np.abs(errores(p, data))))


def ajustar(data: list[tuple[Path, int]]) -> tuple[hough.HoughParams, float]:
    combos = [dict(zip(GRILLA, v)) for v in itertools.product(*GRILLA.values())]
    params = [hough.HoughParams(**c) for c in combos]
    with ProcessPoolExecutor() as ex:
        maes = list(ex.map(_mae, [(p, data) for p in params]))
    k = int(np.argmin(maes))
    for i in np.argsort(maes)[:5]:
        print(f"  train+valid MAE {maes[i]:.2f}  {combos[i]}")
    return params[k], maes[k]


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--dataset", default="subdataset_v2_v5")
    a.add_argument("--perfil", choices=hough.PERFILES, default="limpio")
    a.add_argument("--split", default="test")
    a.add_argument("--ajustar", action="store_true", help="buscar los parámetros con train + valid")
    args = a.parse_args()

    raiz = Path(yaml.safe_load(Path(descargar(args.dataset)).read_text())["path"])
    if args.ajustar:
        print(f"Búsqueda en grilla ({np.prod([len(v) for v in GRILLA.values()])} combinaciones) con train + valid:")
        p, _ = ajustar(fotos(raiz, ["train", "valid"]))
        nombre = "ajustado"
    else:
        p, nombre = hough.PERFILES[args.perfil], args.perfil

    data = fotos(raiz, [args.split])
    err = errores(p, data)
    print(f"\n{args.dataset} / {args.split} ({len(data)} fotos), parámetros {nombre}: "
          f"error de conteo {np.mean(np.abs(err)):.2f} colonias por placa (sesgo {np.mean(err):+.2f})")

    salida = RAIZ / "results" / f"hough_{args.dataset}_{nombre}.csv"
    salida.parent.mkdir(exist_ok=True)
    pd.DataFrame({"foto": [f.name for f, _ in data], "anotadas": [n for _, n in data],
                  "hough": [n + e for (_, n), e in zip(data, err)]}).to_csv(salida, index=False)
    print("guardado en", salida)


if __name__ == "__main__":
    main()
