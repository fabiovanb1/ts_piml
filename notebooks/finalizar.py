#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
finalizar.py
============
Dos tareas:

  A. Resolver los experimentos que faltan usando los clips combinados
     (Mississippi, Missouri, Red River).
  B. Unificar todas las salidas parciales en dos archivos finales.

Reutiliza las funciones de trazadores.py: no duplica logica.

    python finalizar.py            # A y B
    python finalizar.py --solo-unir  # solo B
"""

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("GDAL_CACHEMAX", "256")
os.environ.setdefault("VSI_CACHE", "FALSE")

import numpy as np
import pandas as pd
import rasterio

from trazadores import (OUT, RAIZ, UMBRALES, aca_en_punto, exportar_poligonos,
                        guardar_tif, leer_puntos, resolver)

# Carpetas donde estan los clips combinados. Si los dejaste junto a los
# tiles sueltos, apunta aqui a esa misma carpeta.
CLIP_DIR = RAIZ / "data/raw/DEM/DIR"
CLIP_ACA = RAIZ / "data/raw/DEM/ACA"

# Los que faltan por resolver.
PENDIENTES = [
    "MIS_091365_S", "MIS_31168_S", "MIS_8768_S",
    "MISS_111367_S",
    "RED_4771_S", "RED_41471_S", "RED_31372_S", "RED_61272_S",
]

RAM_GB_GRANDES = 24.0     # los gigantes necesitan mas holgura


# ===========================================================================
# A. RESOLVER CON LOS CLIPS
# ===========================================================================
def fuentes_disponibles(carpeta, sufijo):
    """Cataloga los .tif con sus limites, para elegir por cobertura.

    Se prefiere el de MAYOR extension entre los que contienen el punto: un
    clip de dos tiles cubre lo que uno solo no, que es justo el motivo de
    haberlos creado.
    """
    out = []
    for p in sorted(carpeta.glob("*.tif")):
        try:
            with rasterio.open(p) as s:
                b = s.bounds
                out.append({"ruta": p, "bounds": b,
                            "area": (b.right - b.left) * (b.top - b.bottom),
                            "clip": sufijo.lower() in p.name.lower()})
        except Exception:                                         # noqa: BLE001
            continue
    return out


def elegir_fuente(fuentes, lon, lat):
    """El .tif de mayor extension que contiene el punto, con los clips
    primero: son los que se crearon para que la cuenca quepa entera."""
    dentro = [f for f in fuentes
              if f["bounds"].left <= lon <= f["bounds"].right
              and f["bounds"].bottom <= lat <= f["bounds"].top]
    if not dentro:
        return None
    dentro.sort(key=lambda f: (f["clip"], f["area"]), reverse=True)
    return dentro[0]["ruta"]


def resolver_pendientes(p):
    import trazadores

    fdir = fuentes_disponibles(CLIP_DIR, "clip")
    faca = fuentes_disponibles(CLIP_ACA, "clip")
    print(f"  {len(fdir)} archivos DIR, {len(faca)} ACA "
          f"({sum(f['clip'] for f in fdir)} son clips combinados)\n")

    ram_previo = trazadores.RAM_GB
    trazadores.RAM_GB = RAM_GB_GRANDES

    hechos, puntos = [], []
    for i, exp_id in enumerate(PENDIENTES, 1):
        g = p[p.exp_id == exp_id]
        if g.empty:
            print(f"  {exp_id}: no esta en el CSV")
            continue
        u = g.sort_values("orden").iloc[-1]
        rd = elegir_fuente(fdir, float(u["lon"]), float(u["lat"]))
        ra = elegir_fuente(faca, float(u["lon"]), float(u["lat"]))
        print(f"=== [{i}/{len(PENDIENTES)}] {exp_id}  ({g.iloc[0]['rio']}) ===")
        if rd is None or ra is None:
            print(f"    ningun archivo cubre ({u['lat']:.4f}, {u['lon']:.4f})")
            continue
        print(f"    fuente: {rd.name}", flush=True)
        with rasterio.open(rd) as s:
            res = abs(s.transform.a)
            b = s.bounds
            print(f"      cubre lon {b.left:.1f} a {b.right:.1f}, "
                  f"lat {b.bottom:.1f} a {b.top:.1f}")
        try:
            r = resolver(exp_id, g, rd, ra, res)
        except Exception as e:                                    # noqa: BLE001
            print(f"    FALLO: {type(e).__name__}: {str(e)[:150]}")
            continue
        if r is None:
            continue
        r["tif"] = guardar_tif(r)
        puntos.append(r.pop("puntos"))
        for k in ("mask", "transform", "crs"):
            r.pop(k)
        r["rio"] = g.iloc[0]["rio"]
        hechos.append(r)
        pd.DataFrame(hechos).to_csv(OUT / "cuencas_pendientes.csv", index=False)
        pd.concat(puntos, ignore_index=True).to_csv(
            OUT / "areas_pendientes.csv", index=False)

    trazadores.RAM_GB = ram_previo
    if hechos:
        print(f"\n  {len(hechos)}/{len(PENDIENTES)} resueltos")
    return hechos


# ===========================================================================
# B. UNIFICAR
# ===========================================================================
ARCHIVOS_AREAS = ["areas.csv", "areas_completadas.csv", "areas_reparadas.csv",
                  "areas_pendientes.csv"]
ARCHIVOS_CUENCAS = ["cuencas.csv", "cuencas_completadas.csv",
                    "cuencas_reparadas.csv", "cuencas_pendientes.csv"]


def unir(archivos, claves, etiqueta):
    """Une las salidas parciales quedandose con la version MAS RECIENTE.

    El orden de la lista es el de antiguedad: los archivos posteriores
    corrigen a los anteriores, asi que ante duplicados gana el ultimo. Es lo
    que hace que 'reparadas' y 'pendientes' sustituyan a la corrida inicial.
    """
    partes = []
    for nombre in archivos:
        p = OUT / nombre
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d["_origen"] = nombre
        d["_prioridad"] = archivos.index(nombre)
        partes.append(d)
        print(f"    {nombre:28} {len(d):5} filas")
    if not partes:
        print(f"    no hay archivos de {etiqueta}")
        return pd.DataFrame()

    d = pd.concat(partes, ignore_index=True)
    claves = [c for c in claves if c in d.columns]
    antes = len(d)
    d = (d.sort_values("_prioridad")
           .drop_duplicates(subset=claves, keep="last")
           .drop(columns="_prioridad")
           .sort_values(claves)
           .reset_index(drop=True))
    print(f"    {antes} filas -> {len(d)} tras quedarse con la version "
          f"mas reciente de cada {etiqueta}")
    return d


def unificar():
    print("\n" + "=" * 70)
    print("UNIFICANDO AREAS")
    print("=" * 70)
    a = unir(ARCHIVOS_AREAS, ["exp_id", "estacion"], "punto")

    print("\n" + "=" * 70)
    print("UNIFICANDO CUENCAS")
    print("=" * 70)
    c = unir(ARCHIVOS_CUENCAS, ["exp_id"], "cuenca")

    if len(a):
        a.to_csv(OUT / "AREAS_FINAL.csv", index=False)
    if len(c):
        c.to_csv(OUT / "CUENCAS_FINAL.csv", index=False)
        # El shapefile se rehace desde los TIFF que quedaron, para que
        # refleje exactamente las cuencas finales.
        try:
            exportar_poligonos(c)
        except Exception as e:                                    # noqa: BLE001
            print(f"  no se pudo exportar el shapefile: {str(e)[:120]}")

    print("\n" + "=" * 70)
    print("RESUMEN FINAL")
    print("=" * 70)
    if len(a):
        print(f"  puntos            : {len(a)}  "
              f"({int(a.area_km2.notna().sum())} con area)")
        print(f"  experimentos      : {a.exp_id.nunique()}")
    if len(c):
        print(f"  cuencas           : {len(c)}")
        if "ok" in c.columns:
            print(f"  cuadran con ACA   : {int(c.ok.fillna(False).sum())}/{len(c)}")
        tifs = [x for x in c.get("tif", []) if isinstance(x, str)
                and Path(x).exists()]
        print(f"  TIFF existentes   : {len(tifs)}/{len(c)}")

    if len(a) and len(c):
        sin = sorted(set(a.exp_id) - set(c.exp_id))
        if sin:
            print(f"\n  {len(sin)} experimentos sin cuenca: {sin}")

    if len(a):
        malos = [x for x, g in a.dropna(subset=["area_km2"]).groupby("exp_id")
                 if not g.sort_values("orden").area_km2.is_monotonic_increasing]
        print(f"\n  areas no monotonas: {len(malos)}"
              f"{'  ' + str(malos) if malos else ''}")
        ant = a[(a.exp_id == "ANT_52769_S") & (a.estacion == "INJ")]
        if len(ant):
            print(f"  control Antietam  : {ant.area_km2.iloc[0]:,.1f} km2 "
                  "(esperado ~242)")
    print(f"\n-> {OUT / 'AREAS_FINAL.csv'}")
    print(f"-> {OUT / 'CUENCAS_FINAL.csv'}")
    return a, c


# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-unir", action="store_true")
    a, _ = ap.parse_known_args()

    if not a.solo_unir:
        print("=" * 70)
        print("RESOLVIENDO LOS PENDIENTES CON LOS CLIPS COMBINADOS")
        print("=" * 70)
        resolver_pendientes(leer_puntos())
    unificar()


if __name__ == "__main__":
    main()