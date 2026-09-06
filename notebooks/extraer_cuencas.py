#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
areas_y_cuencas.py
==================
Para cada experimento:
  - area de drenaje acumulada en la inyeccion y en cada BTC   (ACA)
  - cuenca aportante del ultimo BTC, guardada como TIFF       (DIR)

Los TIFF salen en EPSG:4326, uint8, 0/1, listos para subir a Earth Engine y
sacar PRISM encima.

    python areas_y_cuencas.py
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pysheds.grid import Grid

# --- RUTAS -----------------------------------------------------------------
CSV = Path("data/raw/PINN_data/Final_Location.csv")
ACA_TILES = Path("data/raw/DEM/ACA")
DIR_TILES = Path("data/raw/DEM/DIR")
DEM_TILES = Path("data/raw/DEM/DEM")   # opcional, solo para la pendiente
OUT = Path("data/processed/salida")

UMBRAL = 1.0     # km2 de acumulacion para considerar que hay cauce
RADIO = 10       # celdas de busqueda al enganchar el punto al cauce


def ruta_tile(tile, carpeta):
    """Encuentra el .tif del tile por coincidencia del identificador, sin
    exigir un nombre exacto: las descargas de HydroSHEDS vienen con nombres
    variados."""
    c = [p for p in carpeta.glob("*.tif") if tile.lower() in p.name.lower()]
    if not c:
        raise FileNotFoundError(f"no hay .tif de {tile} en {carpeta}")
    return c[0]


def tile_de(lon, lat):
    """El tile se deduce de la coordenada, no del CSV: cinco puntos del
    Mississippi caen cerca del borde y tienen el tile mal asignado."""
    la = int(math.floor(lat / 10) * 10)
    lo = int(math.floor(lon / 10) * 10)
    return (f"{'N' if la >= 0 else 'S'}{abs(la):02d}"
            f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}")


# --- 1. PUNTOS -------------------------------------------------------------
def leer_puntos():
    d = pd.read_csv(CSV, sep=";")
    d.columns = [c.strip() for c in d.columns]
    d["RIVER"] = d["RIVER"].replace("", np.nan).ffill().str.strip()

    # 'ANT 5-27-69 S1' -> rio, fecha, estacion. La letra importa: 'SA1' y
    # 'SB1' del mismo dia son inyecciones distintas, no dos estaciones.
    p = d.CODE.str.strip().str.extract(
        r"^(?P<pre>.+?)\s+(?P<fecha>\S+)\s+(?P<serie>[A-Za-z]+)(?P<num>\d+)")
    d = pd.concat([d, p], axis=1)
    d["exp_id"] = d.pre + "_" + d.fecha.str.replace("-", "") + "_" + d.serie
    d["num"] = pd.to_numeric(d.num)

    filas = []
    for exp, g in d.groupby("exp_id"):
        g = g.sort_values("num")
        f = g.iloc[0]
        filas.append({"exp_id": exp, "rio": f["RIVER"], "estacion": "INJ",
                      "orden": 0,
                      "lon": f["INJECTION LON"], "lat": f["INJECTION LAT"]})
        for _, r in g.iterrows():
            filas.append({"exp_id": exp, "rio": r["RIVER"],
                          "estacion": f"{r['serie']}{r['num']}",
                          "orden": int(r["num"]),
                          "lon": r["BTC LON"], "lat": r["BTC LAT"]})
    p = pd.DataFrame(filas)
    p["tile"] = [tile_de(lo, la) for lo, la in zip(p.lon, p.lat)]
    return p


# --- 2. AREA EN CADA PUNTO -------------------------------------------------
def areas(p):
    """Engancha cada punto al cauce y lee su area acumulada."""
    salida = []
    for tile, g in p.groupby("tile"):
        ruta = ruta_tile(tile, ACA_TILES)
        print(f"  ACA {tile}: {len(g)} puntos  ({ruta.name})", flush=True)
        with rasterio.open(ruta) as src:
            b = src.bounds
            for _, r in g.iterrows():
                fila = {**r.to_dict(), "area_km2": np.nan,
                        "lon_snap": np.nan, "lat_snap": np.nan}
                if not (b.left <= r.lon <= b.right and b.bottom <= r.lat <= b.top):
                    print(f"    FUERA del tile: {r.exp_id} {r.estacion}")
                    salida.append(fila)
                    continue

                f0, c0 = src.index(r.lon, r.lat)
                w = rasterio.windows.Window(max(0, c0 - RADIO),
                                            max(0, f0 - RADIO),
                                            2 * RADIO + 1, 2 * RADIO + 1)
                a = src.read(1, window=w, boundless=True, fill_value=0)

                # La celda de cauce MAS CERCANA, no la de mayor acumulacion:
                # preferir la mayor arrastraria el punto al rio grande vecino.
                cauce = np.argwhere(a >= UMBRAL)
                if len(cauce):
                    cen = np.array([f0 - int(w.row_off), c0 - int(w.col_off)])
                    dist = np.hypot(*(cauce - cen).T)
                    i = cauce[int(np.argmin(dist))]
                    lon_s, lat_s = src.xy(int(w.row_off) + i[0],
                                          int(w.col_off) + i[1])
                    fila.update({"area_km2": float(a[i[0], i[1]]),
                                 "lon_snap": lon_s, "lat_snap": lat_s,
                                 "dist_snap_celdas": float(dist.min())})
                salida.append(fila)
    return pd.DataFrame(salida)


# --- 3. CUENCA DEL ULTIMO BTC ----------------------------------------------
def cuenca(fila):
    """Delinea la cuenca del punto, calcula su pendiente y guarda el TIFF.

    El orden importa: la pendiente se calcula ANTES de clip_to, cuando el
    DEM y la mascara comparten la misma vista del grid y tienen la misma
    forma. Despues del recorte el bbox puede quedar degenerado en cuencas
    pequenas y la lectura del DEM falla.
    """
    ruta = ruta_tile(fila["tile"], DIR_TILES)
    lado = math.sqrt(max(fila["area_km2"], 1.0)) / 111.0      # grados, aprox
    bbox = (fila["lon_snap"] - 3 * lado, fila["lat_snap"] - 3 * lado,
            fila["lon_snap"] + 3 * lado, fila["lat_snap"] + 3 * lado)

    # Recortar la ventana al tile. Sin esto, una cuenca como la del
    # Mississippi (1.8 millones de km2) pide raiz(A)/111 = 12 grados, por 3
    # son 72 grados de lado: siete veces el tile. pysheds devuelve entonces
    # una ventana desplazada y el punto de salida cae fuera de ella.
    with rasterio.open(ruta) as src:
        t = src.bounds
        res = abs(src.transform.a)
    bbox = (max(bbox[0], t.left + res), max(bbox[1], t.bottom + res),
            min(bbox[2], t.right - res), min(bbox[3], t.top - res))
    if not (bbox[0] < fila["lon_snap"] < bbox[2]
            and bbox[1] < fila["lat_snap"] < bbox[3]):
        raise ValueError(
            f"el punto ({fila['lon_snap']:.4f}, {fila['lat_snap']:.4f}) no "
            f"cae dentro del tile {fila['tile']}")

    grid = Grid.from_raster(str(ruta), window=bbox)
    fdir = grid.read_raster(str(ruta), window=bbox)
    # snap="center", NO el "corner" por defecto de pysheds. Con corner el
    # punto se ajusta a la esquina de celda mas cercana, y segun donde caiga
    # dentro de su celda puede desplazarse a una vecina fuera del cauce: la
    # cuenca sale entonces de 1 a 5 celdas aunque ACA diga 475 o 34,000 km2.
    catch = grid.catchment(x=fila["lon_snap"], y=fila["lat_snap"],
                           fdir=fdir, xytype="coordinate", snap="center")

    # Si la cuenca toca el borde de la ventana esta truncada. Pasa en los
    # rios grandes: el Mississippi en Baton Rouge drena desde Montana y no
    # cabe en un tile de 10x10 grados.
    m = np.asarray(catch, dtype=bool)
    truncada = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())

    # Area implicita en el numero de celdas, para contrastarla con ACA. Si
    # difieren mucho, la delineacion fallo aunque el TIFF se haya escrito.
    res = abs(grid.affine.a)
    a_celda = (res * 111_320.0) ** 2 * math.cos(math.radians(fila["lat_snap"]))
    a_del = m.sum() * a_celda / 1e6
    r = {"truncada": truncada, "celdas": int(m.sum()),
         "area_delineada_km2": float(a_del),
         "razon_delineada_aca": float(a_del / fila["area_km2"])
         if fila["area_km2"] else np.nan}
    r.update(pendiente(fila["tile"], grid, bbox, m))

    grid.clip_to(catch)
    OUT.joinpath("cuencas").mkdir(parents=True, exist_ok=True)
    tif = OUT / "cuencas" / f"{fila['exp_id']}.tif"
    grid.to_raster(catch, str(tif), dtype=np.uint8, compress="LZW")
    r["tif"] = str(tif)
    return r


def pendiente(tile, grid, bbox, mask):
    """Pendiente media de la cuenca, si hay DEM disponible.

    Tres detalles que cambian el numero y hay que declarar en el paper:

    1. El DEM esta en grados, asi que no se puede derivar directo: el paso
       en x depende de la latitud (111320*cos(lat) m por grado) y el de y
       no. Se convierten ambos a metros antes del gradiente.
    2. Se deriva sobre el DEM CRUDO. Con el acondicionado, rellenar
       depresiones aplana el terreno y sesga la media hacia abajo.
    3. La media depende de la resolucion: a 30 m sale mayor que a 90 m para
       la misma cuenca. Por eso se reporta dem_res_m.
    """
    try:
        ruta = ruta_tile(tile, DEM_TILES)
    except (FileNotFoundError, OSError):
        return {}
    try:
        dem = grid.read_raster(str(ruta), window=bbox)
        z = np.asarray(grid.view(dem), dtype="float64")
    except Exception:
        return {}
    if z.shape != mask.shape or mask.sum() < 4:
        return {}

    z = np.where(mask, z, np.nan)
    z[z <= -9000] = np.nan
    if np.isnan(z).all():
        return {}

    lat = (bbox[1] + bbox[3]) / 2
    res = abs(grid.affine.a)
    py = res * 111_320.0
    px = res * 111_320.0 * math.cos(math.radians(lat))
    dzdy, dzdx = np.gradient(z, py, px)
    g = np.hypot(dzdx, dzdy)
    return {"pend_pct": float(np.nanmean(g) * 100),
            "pend_deg": float(np.nanmean(np.degrees(np.arctan(g)))),
            "pend_mediana_deg": float(np.nanmedian(np.degrees(np.arctan(g)))),
            "elev_media_m": float(np.nanmean(z)),
            "relieve_m": float(np.nanmax(z) - np.nanmin(z)),
            "dem_res_m": float(px)}


# --- 4. TODO JUNTO ---------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = leer_puntos()
    print(f"{len(p)} puntos, {p.exp_id.nunique()} experimentos, "
          f"{p.tile.nunique()} tiles\n")

    d = areas(p)

    print("\nDelineando la cuenca del ultimo BTC de cada experimento:")
    filas = []
    for exp, g in d.groupby("exp_id"):
        u = g.sort_values("orden").iloc[-1]
        if not np.isfinite(u.get("area_km2", np.nan)):
            continue
        try:
            r = cuenca(u)
            filas.append({"exp_id": exp, "rio": u["rio"],
                          "estacion_final": u["estacion"],
                          "area_final_km2": u["area_km2"], **r})
            mala = not (0.5 < r.get("razon_delineada_aca", 0) < 2.0)
            aviso = ("  TRUNCADA" if r["truncada"] else "") + \
                    ("  DELINEACION MALA" if mala else "")
            print(f"  {exp:18} {u['area_km2']:12,.1f} km2  "
                  f"{r['celdas']:9,} celdas{aviso}", flush=True)
        except Exception as e:
            print(f"  {exp:18} fallo: {e}")

    d.to_csv(OUT / "areas.csv", index=False)
    e = pd.DataFrame(filas)
    e.to_csv(OUT / "cuencas.csv", index=False)

    if len(e) and "pend_deg" in e.columns:
        n = int(e.pend_deg.notna().sum())
        print(f"\ncuencas con pendiente: {n}/{len(e)}")
        if n:
            print(f"  pendiente media: {e.pend_deg.min():.2f} a "
                  f"{e.pend_deg.max():.2f} grados "
                  f"(mediana {e.pend_deg.median():.2f})")
    else:
        print("\nSin pendiente: no encontre DEM en", DEM_TILES)
        print("  Baja el DEM de HydroSHEDS de los mismos tiles, o calcula la")
        print("  pendiente en Earth Engine sobre las cuencas que ya subes")
        print("  para el PRISM: ee.Terrain.slope(ee.Image('USGS/3DEP/10m'))")

    print(f"\n{int(d.area_km2.notna().sum())}/{len(d)} puntos con area")
    print(f"{len(e)} cuencas en TIFF -> {OUT / 'cuencas'}")
    if len(e) and "razon_delineada_aca" in e.columns:
        mal = e[~e.razon_delineada_aca.between(0.5, 2.0)]
        print(f"\ncuencas cuya area delineada NO cuadra con ACA: {len(mal)}")
        for x in mal.itertuples():
            print(f"  {x.exp_id:18} ACA {x.area_final_km2:12,.1f} km2  vs "
                  f"delineada {x.area_delineada_km2:12,.1f} km2")

    if len(e) and e.truncada.any():
        print(f"\n{int(e.truncada.sum())} cuencas TRUNCADAS: se salen del tile.")
        for x in e[e.truncada].itertuples():
            print(f"  {x.exp_id:18} {x.area_final_km2:,.0f} km2")
        print("  Para esas hay que unir tiles vecinos con gdalbuildvrt, o")
        print("  usar HydroBASINS de HydroSHEDS v2, que ya vienen delineadas.")

    # El area tiene que crecer hacia aguas abajo. Si no crece, algun punto
    # se engancho al rio equivocado.
    malos = [x for x, g in d.dropna(subset=["area_km2"]).groupby("exp_id")
             if not g.sort_values("orden").area_km2.is_monotonic_increasing]
    print(f"\nexperimentos con area no monotona: {len(malos)}")
    for x in malos:
        print(f"  revisar: {x}")

    ant = d[(d.exp_id == "ANT_52769_S") & (d.estacion == "INJ")]
    if len(ant):
        print(f"\ncontrol Antietam en la inyeccion: "
              f"{ant.area_km2.iloc[0]:,.1f} km2   (esperado ~242)")


if __name__ == "__main__":
    main()