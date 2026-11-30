"""Conteo clásico de colonias con la transformada circular de Hough (sin inteligencia artificial).

    python -m colonias.hough foto.jpg
    python -m colonias.hough carpeta/ -o results/hough
    python -m colonias.hough data/subdataset_v2_v5/test/images --perfil limpio

Réplica del método de Rehman et al. (2025), "A comparison of bacterial colonies count from Petri
dishes utilizing Hough transform and traditional manual counting" (arXiv:2505.20365):

    recortar la placa y llevarla a 512 x 512 -> grises + CLAHE -> realce laplaciano
    -> umbral adaptativo -> transformada circular de Hough (80 % central de la placa) -> conteo

El paper no publica sus parámetros: los de HoughParams se eligieron probando sobre unas 100 placas
del dataset de Rodrigues et al. (2022). Código original: github.com/Tachoviendo/trasformadaHough.

Salida de la CLI: <salida>/conteos.csv (foto, colonias, segundos) y <salida>/anotadas/ (paneles
placa | binarizada | círculos).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

TAM = 512
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class HoughParams:
    dp: float = 1.2
    min_dist: int = 6
    param1: int = 100      # umbral alto de Canny
    param2: int = 11       # umbral del acumulador (más bajo = más círculos)
    min_radius: int = 3
    max_radius: int = 18
    block: int = 31        # vecindario del umbral adaptativo
    c: int = -18           # desplazamiento del umbral (más negativo = más estricto)
    min_fill: float = 0.5  # fracción mínima del círculo que tiene que ser colonia
    borde: float = 0.80    # fracción del radio de la placa que se analiza


# Perfiles de parámetros:
# * RODRIGUES: los de arriba, elegidos sobre ~100 placas de Rodrigues et al. (2022), 3024 x 4032 px.
# * LIMPIO: ajustados con train + valid del set limpio (subdataset_v2_v5, 126 fotos, búsqueda en
#   grilla sobre param2, c, min_fill y borde). En sus 31 fotos de test: error de conteo 1,48
#   colonias por placa (los parámetros de RODRIGUES dan 2,81).
PERFILES = {
    "rodrigues": HoughParams(),
    "limpio": HoughParams(param2=14, min_fill=0.7),
}


@dataclass
class Resultado:
    circulos: list[tuple[int, int, int]] = field(default_factory=list)
    segundos: float = 0.0
    etapas: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def conteo(self) -> int:
        return len(self.circulos)


def ubicar_placa(bgr: np.ndarray) -> tuple[int, int, int]:
    """La placa es la mancha clara más grande sobre el fondo oscuro: devuelve (x, y, radio)."""
    gris = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (9, 9), 0)
    _, mask = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gris.shape
    if contornos:
        (x, y), r = cv2.minEnclosingCircle(max(contornos, key=cv2.contourArea))
        if r > 0.2 * min(h, w):
            return int(x), int(y), int(r)
    return w // 2, h // 2, min(h, w) // 2


def desovalar(bgr: np.ndarray, tolerancia: float = 0.15) -> np.ndarray:
    """Si la placa quedó ovalada (foto reescalada a cuadrado, como exporta Roboflow), la estira
    en el eje corto para que vuelva a ser un círculo. Una placa redonda no se toca."""
    gris = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (9, 9), 0)
    _, mask = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return bgr
    c = max(contornos, key=cv2.contourArea)
    if len(c) < 5 or cv2.contourArea(c) < 0.05 * gris.size:
        return bgr
    _, _, ancho, alto = cv2.boundingRect(c)
    razon = ancho / alto
    if abs(razon - 1) <= tolerancia:
        return bgr
    h, w = bgr.shape[:2]
    if razon < 1:   # más alta que ancha: estirar en x
        return cv2.resize(bgr, (round(w / razon), h), interpolation=cv2.INTER_CUBIC)
    return cv2.resize(bgr, (w, round(h * razon)), interpolation=cv2.INTER_CUBIC)


def cargar_placa(foto: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    """Recorta un cuadrado alrededor de la placa y lo lleva a 512 x 512 (sale en BGR).

    Se recorta antes de reescalar: llevar la foto 3:2 directo a 512 x 512 deja la placa ovalada.
    Un ndarray se toma como RGB (lo que entrega Gradio o PIL).
    """
    if isinstance(foto, np.ndarray):
        img = Image.fromarray(foto).convert("RGB")
    elif isinstance(foto, Image.Image):
        img = foto.convert("RGB")
    else:
        img = Image.open(foto).convert("RGB")
    img.thumbnail((1024, 1024))
    bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    bgr = desovalar(bgr)
    x, y, r = ubicar_placa(bgr)
    pad = cv2.copyMakeBorder(bgr, r, r, r, r, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(pad[y: y + 2 * r, x: x + 2 * r], (TAM, TAM), interpolation=cv2.INTER_AREA)


def binarizar(bgr: np.ndarray, p: HoughParams) -> dict[str, np.ndarray]:
    """Grises + CLAHE, realce laplaciano y umbral adaptativo: colonias en blanco."""
    gris = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    blur = cv2.GaussianBlur(gris, (5, 5), 0)
    lap = cv2.Laplacian(blur, cv2.CV_16S, ksize=3)
    realce = cv2.convertScaleAbs(blur.astype(np.int16) - lap // 2)
    binaria = cv2.adaptiveThreshold(realce, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, p.block, p.c)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # rellenar las colonias con forma de anillo (borde claro, centro más plano)
    contornos, _ = cv2.findContours(binaria, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(binaria, contornos, -1, 255, -1)
    return {"gris": gris, "realce": realce, "binaria": binaria}


def contar(foto: str | Path | Image.Image | np.ndarray, p: HoughParams | None = None) -> Resultado:
    p = p or HoughParams()
    t0 = time.perf_counter()
    bgr = cargar_placa(foto)
    etapas = binarizar(bgr, p)
    c = TAM // 2  # la placa ocupa todo el recorte

    mask = np.zeros_like(etapas["gris"])
    cv2.circle(mask, (c, c), int(c * p.borde), 255, -1)
    entrada = cv2.GaussianBlur(cv2.bitwise_and(etapas["binaria"], mask), (5, 5), 1.5)
    crudos = cv2.HoughCircles(entrada, cv2.HOUGH_GRADIENT, dp=p.dp, minDist=p.min_dist,
                              param1=p.param1, param2=p.param2,
                              minRadius=p.min_radius, maxRadius=p.max_radius)
    circulos = []
    if crudos is not None:
        for x, y, r in np.round(crudos[0]).astype(int):
            if not mask[min(y, TAM - 1), min(x, TAM - 1)]:
                continue
            disco = np.zeros_like(mask)
            cv2.circle(disco, (int(x), int(y)), max(int(r), 1), 255, -1)
            dentro = etapas["binaria"][disco > 0]
            if dentro.size and (dentro > 0).mean() >= p.min_fill:
                circulos.append((int(x), int(y), int(r)))

    etapas["bgr"] = bgr
    return Resultado(circulos, time.perf_counter() - t0, etapas)


def dibujar(res: Resultado) -> np.ndarray:
    """Placa con los círculos detectados (BGR)."""
    out = res.etapas["bgr"].copy()
    for x, y, r in res.circulos:
        cv2.circle(out, (x, y), r, (0, 0, 255), 1)
    return out


def panel(res: Resultado) -> np.ndarray:
    """Placa | binarizada | círculos, como la Figura 3 del paper (BGR)."""
    out = dibujar(res)
    cv2.putText(out, f"colonias: {res.conteo}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return np.hstack([res.etapas["bgr"], cv2.cvtColor(res.etapas["binaria"], cv2.COLOR_GRAY2BGR), out])


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("entrada", type=Path, help="una foto o una carpeta (se recorre entera)")
    a.add_argument("-o", "--salida", type=Path, default=Path("results/hough"))
    a.add_argument("--sin-imagenes", action="store_true", help="no guardar los paneles anotados")
    a.add_argument("--perfil", choices=PERFILES, default="rodrigues", help="parámetros: rodrigues o limpio")
    args = a.parse_args()

    fotos = [args.entrada] if args.entrada.is_file() else sorted(
        f for f in args.entrada.rglob("*") if f.suffix.lower() in EXT)
    (args.salida / "anotadas").mkdir(parents=True, exist_ok=True)
    filas = ["foto,colonias,segundos"]
    for f in fotos:
        res = contar(f, PERFILES[args.perfil])
        rel = f.relative_to(args.entrada) if args.entrada.is_dir() else Path(f.name)
        if not args.sin_imagenes:
            cv2.imwrite(str(args.salida / "anotadas" / f"{'__'.join(rel.with_suffix('').parts)}.jpg"), panel(res))
        filas.append(f'"{rel}",{res.conteo},{res.segundos:.4f}')
        print(f"{rel}: {res.conteo} colonias ({res.segundos * 1000:.0f} ms)")
    (args.salida / "conteos.csv").write_text("\n".join(filas) + "\n")
    print(f"\n{len(fotos)} fotos -> {args.salida}/conteos.csv")


if __name__ == "__main__":
    main()
