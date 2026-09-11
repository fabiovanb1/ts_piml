#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
areas_sueltas.py
================
Extrae el area acumulada de los puntos cuyos experimentos no llegaron a
delinearse.

En trazadores.py las areas salian de resolver(), asi que si la cuenca no
cerraba tampoco se guardaban las areas. No tienen por que estar acopladas:
el area solo necesita leer ACA en la celda de cauce mas cercana al punto,
sin delinear nada. Cuesta milisegundos y funciona para el Mississippi igual
que para Stringer.

    python areas_sueltas.py
"""

import math
import os
from pathlib import Path

os.environ.setdefault("GDAL_CACHEMAX", "256")

import numpy as np
import pandas as pd
import rasterio

from trazadores import ACA_TILES, OUT, UMBRALES, leer_puntos

RADIO = 25          # celdas de busqueda alrededor del punto


def tile_de(lon, lat):
    la, lo = int(math.floor(lat / 10) * 10), int(math.floor(lon / 10) * 10)
    return (f"{'N' if la >= 0 else 'S'}{abs(la):02d}"
            f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}")


def fuente(lon, lat):
    """El .tif que contiene el punto. Prefiere el tile suelto: para leer un
    valor puntual no hace falta un clip combinado."""
    cands = []
    for p in sorted(ACA_TILES.glob("*.tif")):
        with rasterio.open(p) as s:
            b = s.bounds
            if b.left <= lon <= b.right and b.bottom <= lat <= b.top:
                cands.append((abs(b.right - b.left), p))
    if not cands:
        return None
    cands.sort()                      # el de menor extension primero
    return cands[0][1]


def area_en(lon, lat):
    """ACA en la celda de cauce mas cercana, bajando el umbral si hace falta."""
    r = fuente(lon, lat)
    if r is None:
        return np.nan, np.nan, np.nan, None
    with rasterio.open(r) as s:
        f, c = s.index(lon, lat)
        a = s.read(1, window=rasterio.windows.Window(
            c - RADIO, f - RADIO, 2 * RADIO + 1, 2 * RADIO + 1),
            boundless=True, fill_value=0)
        res = abs(s.transform.a)
    cen = np.array([RADIO, RADIO])
    for u in UMBRALES:
        ok = np.argwhere(a >= u)
        if len(ok):
            d = np.hypot(*(ok - cen).T)
            i = ok[int(np.argmin(d))]
            m = res * 111_320.0 * math.cos(math.radians(lat))
            return float(a[i[0], i[1]]), u, float(d.min() * m), r.name
    return np.nan, np.nan, np.nan, r.name


def main():
    p = leer_puntos()
    ya = set()
    f = OUT / "AREAS_FINAL.csv"
    if f.exists():
        d = pd.read_csv(f)
        ya = set(d.loc[d.area_km2.notna(), "exp_id"])
        print(f"  {len(ya)} experimentos ya tienen area")

    faltan = sorted(set(p.exp_id) - ya)
    if not faltan:
        print("  no falta ninguno")
        return
    print(f"  {len(faltan)} sin area: {faltan}\n")

    filas = []
    for exp_id in faltan:
        g = p[p.exp_id == exp_id].sort_values("orden")
        print(f"=== {exp_id}  ({g.iloc[0]['rio']}) ===")
        for _, r in g.iterrows():
            a, u, dist, src = area_en(float(r["lon"]), float(r["lat"]))
            filas.append({**r.to_dict(), "area_km2": a, "umbral": u,
                          "dist_snap_m": dist, "fuente": src})
            print(f"  {r['estacion']:6} {a:14,.1f} km2  "
                  f"(umbral {u}, snap {dist:,.0f} m, {src})")
        sub = pd.DataFrame(filas)
        sub = sub[sub.exp_id == exp_id].sort_values("orden")
        mono = sub.area_km2.is_monotonic_increasing
        print(f"  monotona: {mono}\n")

    d = pd.DataFrame(filas)
    d.to_csv(OUT / "areas_sueltas.csv", index=False)
    print(f"-> {OUT / 'areas_sueltas.csv'}")
    print("   Anadelo a ARCHIVOS_AREAS en finalizar.py y vuelve a unificar.")


if __name__ == "__main__":
    main()