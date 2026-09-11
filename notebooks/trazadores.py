#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
trazadores.py
=============
Todo en uno. Para cada experimento con trazadores:

  - area de drenaje acumulada en la inyeccion y en cada BTC
  - cuenca aportante del ultimo BTC, como GeoTIFF recortado
  - un shapefile con todas las cuencas, para subir a Earth Engine

Entrada:  data/raw/PINN_data/Final_Location.csv
          data/raw/DEM/ACA/*.tif   HydroSHEDS v2, area acumulada en km2
          data/raw/DEM/DIR/*.tif   HydroSHEDS v2, direccion de flujo D8

Salida:   data/processed/salida/areas.csv
                                 cuencas.csv
                                 cuencas/EXP.tif
                                 cuencas.shp / .geojson

    python trazadores.py

=============================================================================
DECISIONES QUE COSTARON ENCONTRAR
=============================================================================

VENTANA, NO TILE COMPLETO
  Cargar el tile entero (36000x36000) para cada cuenca era lo que hacia que
  una corrida tardara 13 horas. Aqui se lee solo la ventana que la cuenca
  necesita, dimensionada con el area que ya da ACA.

LA VENTANA CUBRE TODOS LOS PUNTOS
  Centrarla en la media de los puntos dejaba fuera la inyeccion: los puntos
  del Antietam abarcan 0.12 grados.

UN VRT CON TODOS LOS TILES
  Resuelve las cuencas que cruzan al tile contiguo (Red River). El VRT es un
  indice de unos KB; la lectura por ventana cruza fronteras sin cargar nada
  de mas.

EL CIERRE SE VERIFICA CONTRA ACA, NO CONTRA EL BORDE
  La lectura rellena con ceros donde no hay datos, asi que una cuenca puede
  quedar cortada SIN tocar ningun borde de la ventana. HydroSHEDS calculo
  ACA con esta misma DIR: si la delineacion no la reproduce, esta mal.

UMBRAL DE CAUCE ADAPTATIVO
  Los arroyos de Stringer miden 3.6 a 5.4 km2. Con el umbral fijo de 10 km2
  no existen como cauce y el enganche se iba a un rio lejano.

ENGANCHE POR TRAYECTORIA
  Los puntos de un experimento estan sobre la misma linea de flujo. Se
  engancha la inyeccion, se traza la ruta aguas abajo con D8 y cada BTC se
  engancha A ESA RUTA. El area crece de forma monotona por construccion.

SIN boundless=True
  Sobre un VRT grande hace que GDAL construya un VRT intermedio carisimo y
  revienta con 'bad allocation'. El bbox se recorta antes a los limites.

LECTURA POR FRANJAS
  Pedirle a GDAL un bloque de 1.4 GB de golpe agota su cache de bloques.
=============================================================================
"""

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

# Antes de importar rasterio: GDAL fallaba pidiendo 2 MB dentro de una
# lectura de 1.4 GB. No era falta de RAM sino su cache de bloques.
os.environ.setdefault("GDAL_CACHEMAX", "256")
os.environ.setdefault("VSI_CACHE", "FALSE")

import numpy as np
import pandas as pd
import rasterio
from pysheds.grid import Grid
from pysheds.view import Raster, ViewFinder


# ===========================================================================
# CONFIGURACION
# ===========================================================================
MARCADOR = Path("data/raw/DEM")     # lo que identifica la raiz del proyecto


def raiz_proyecto():
    """Sube hasta encontrar la raiz del proyecto.

    Busca data/raw/DEM, no solo 'data': basta que exista una carpeta 'data'
    vacia dentro de notebooks/ para que una comprobacion mas laxa se quede
    ahi y luego falle con 'no hay .tif en notebooks/data/raw/DEM/DIR'.
    """
    for base in (Path.cwd(), *Path.cwd().parents):
        if (base / MARCADOR).is_dir():
            return base
    # Si no aparece, se avisa con lo que se probo en vez de fallar despues.
    probadas = [str(b / MARCADOR) for b in (Path.cwd(), *Path.cwd().parents)][:4]
    raise FileNotFoundError(
        "no encuentro la raiz del proyecto. Se busco " + MARCADOR.as_posix()
        + " en:\n  " + "\n  ".join(probadas)
        + "\nSi tu estructura es otra, fija RAIZ a mano:\n"
        "  RAIZ = Path(r'C:\\Users\\fa.vanegas303\\ts_piml')")


RAIZ = raiz_proyecto()
CSV = RAIZ / "data/raw/PINN_data/Final_Location.csv"
ACA_TILES = RAIZ / "data/raw/DEM/ACA"
DIR_TILES = RAIZ / "data/raw/DEM/DIR"
OUT = RAIZ / "data/processed/salida"

DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32)     # N, NE, E, SE, S, SW, W, NW
UMBRALES = (10.0, 1.0, 0.1, 0.01)          # km2, se prueban en este orden
TOL_RUTA_M = 2000.0                        # BTC mas lejos de la ruta: sospechoso
RAM_GB = 8.0                               # presupuesto de la ventana
MAX_INTENTOS = 6                           # expansiones antes de rendirse
AVISO_DESPROPORCION = 20                   # veces el area de la inyeccion

SOLO = []          # lista de exp_id para rehacer solo esos; vacio = todos

# D8 de HydroSHEDS -> (dfila, dcolumna). La fila CRECE hacia el sur.
D8 = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1),
      16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}


# ===========================================================================
# 1. PUNTOS
# ===========================================================================
def leer_puntos():
    """Un renglon por punto, con exp_id y orden.

    Rarezas del archivo fuente que se resuelven aqui:
      - separador ';' y RIVER solo en la primera fila de cada bloque
      - 'SA1' y 'SB1' del mismo dia son INYECCIONES distintas, no dos
        estaciones de la misma: la letra de serie va en el exp_id
    """
    d = pd.read_csv(CSV, sep=";")
    d.columns = [c.strip() for c in d.columns]
    d["RIVER"] = d["RIVER"].replace("", np.nan).ffill().str.strip()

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
                      "orden": 0, "lon": f["INJECTION LON"],
                      "lat": f["INJECTION LAT"]})
        for _, r in g.iterrows():
            filas.append({"exp_id": exp, "rio": r["RIVER"],
                          "estacion": f"{r['serie']}{r['num']}",
                          "orden": int(r["num"]),
                          "lon": r["BTC LON"], "lat": r["BTC LAT"]})
    return pd.DataFrame(filas)


# ===========================================================================
# 2. VRT Y LECTURA POR VENTANA
# ===========================================================================
def construir_vrt(carpeta, salida):
    """Presenta todos los tiles como un solo raster.

    Se escribe a mano: los tiles de HydroSHEDS estan alineados y comparten
    CRS y resolucion, asi que basta colocarlos en una rejilla comun. Evita
    depender de gdalbuildvrt en el PATH.
    """
    tifs = sorted(carpeta.glob("*.tif"))
    if not tifs:
        raise FileNotFoundError(f"no hay .tif en {carpeta}")
    info = []
    for t in tifs:
        with rasterio.open(t) as s:
            info.append((str(t.resolve()), s.bounds, s.width, s.height,
                         s.transform, s.dtypes[0], s.nodata, s.crs))
    res = abs(info[0][4].a)
    x0 = min(i[1].left for i in info)
    y1 = max(i[1].top for i in info)
    W = int(round((max(i[1].right for i in info) - x0) / res))
    H = int(round((y1 - min(i[1].bottom for i in info)) / res))
    tipo = {"uint8": "Byte", "int16": "Int16", "uint16": "UInt16",
            "int32": "Int32", "float32": "Float32",
            "float64": "Float64"}[info[0][5]]

    root = ET.Element("VRTDataset", rasterXSize=str(W), rasterYSize=str(H))
    ET.SubElement(root, "SRS").text = info[0][7].to_wkt()
    ET.SubElement(root, "GeoTransform").text = f"{x0}, {res}, 0.0, {y1}, 0.0, {-res}"
    banda = ET.SubElement(root, "VRTRasterBand", dataType=tipo, band="1")
    if info[0][6] is not None:
        ET.SubElement(banda, "NoDataValue").text = str(info[0][6])
    for t, b, w, h, _, _, nod, _ in info:
        src = ET.SubElement(banda, "ComplexSource")
        ET.SubElement(src, "SourceFilename", relativeToVRT="0").text = t
        ET.SubElement(src, "SourceBand").text = "1"
        ET.SubElement(src, "SourceProperties", RasterXSize=str(w),
                      RasterYSize=str(h), DataType=tipo,
                      BlockXSize="512", BlockYSize="512")
        ET.SubElement(src, "SrcRect", xOff="0", yOff="0", xSize=str(w), ySize=str(h))
        ET.SubElement(src, "DstRect",
                      xOff=str(int(round((b.left - x0) / res))),
                      yOff=str(int(round((y1 - b.top) / res))),
                      xSize=str(w), ySize=str(h))
        if nod is not None:
            ET.SubElement(src, "NODATA").text = str(nod)
    salida.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(salida, encoding="utf-8", xml_declaration=False)
    print(f"  VRT con {len(tifs)} tiles: {W:,} x {H:,} -> {salida.name}")
    return salida


def recortar_a_raster(ruta, bbox):
    with rasterio.open(ruta) as s:
        b = s.bounds
    return [max(bbox[0], b.left), max(bbox[1], b.bottom),
            min(bbox[2], b.right), min(bbox[3], b.top)]


def leer_ventana(ruta, bbox):
    """Lee una ventana, por franjas de filas y sin boundless."""
    with rasterio.open(ruta) as s:
        w = (rasterio.windows.from_bounds(*bbox, s.transform)
             .round_offsets().round_lengths())
        h, an = int(w.height), int(w.width)
        arr = np.empty((h, an), dtype=s.dtypes[0])
        paso = max(1, min(h, 2000))
        for f0 in range(0, h, paso):
            f1 = min(h, f0 + paso)
            arr[f0:f1] = s.read(1, window=rasterio.windows.Window(
                w.col_off, w.row_off + f0, an, f1 - f0))
        return arr, s.window_transform(w), s.crs


def aca_en_punto(vrt_aca, lon, lat, radio=25):
    """Area acumulada en la celda de cauce mas cercana al punto."""
    with rasterio.open(vrt_aca) as s:
        f, c = s.index(lon, lat)
        a = s.read(1, window=rasterio.windows.Window(
            c - radio, f - radio, 2 * radio + 1, 2 * radio + 1),
            boundless=True, fill_value=0)
    cen = np.array([radio, radio])
    for u in UMBRALES:
        ok = np.argwhere(a >= u)
        if len(ok):
            i = ok[int(np.argmin(np.hypot(*(ok - cen).T)))]
            return float(a[i[0], i[1]])
    return 1.0


# ===========================================================================
# 3. ENGANCHE POR TRAYECTORIA
# ===========================================================================
def trazar(d8, f, c, maximo=3_000_000):
    """Camino aguas abajo siguiendo D8 hasta el sumidero o el borde."""
    ruta, vistos = [(f, c)], {(f, c)}
    H, W = d8.shape
    for _ in range(maximo):
        code = int(d8[f, c])
        if code not in D8:
            break
        df, dc = D8[code]
        f, c = f + df, c + dc
        if not (0 <= f < H and 0 <= c < W) or (f, c) in vistos:
            break
        vistos.add((f, c))
        ruta.append((f, c))
    return ruta


def enganchar(g, aca, d8, tr, umbral):
    """Inyeccion al cauce; cada BTC a la RUTA de la inyeccion.

    Enganchar cada punto por separado al cauce mas cercano es lo que mandaba
    estaciones de Difficult Run al Potomac, que pasaba a 0.2 m. Sobre la
    ruta del trazador eso es imposible.
    """
    inv = ~tr
    g = g.sort_values("orden")
    iny = g.iloc[0]
    c0, f0 = inv * (float(iny["lon"]), float(iny["lat"]))
    f0, c0 = int(f0), int(c0)
    R = 20
    fa, fb = max(0, f0 - R), min(aca.shape[0], f0 + R + 1)
    ca, cb = max(0, c0 - R), min(aca.shape[1], c0 + R + 1)
    ok = np.argwhere(aca[fa:fb, ca:cb] >= umbral)
    if len(ok) == 0:
        return None
    d = np.hypot(ok[:, 0] - (f0 - fa), ok[:, 1] - (c0 - ca))
    i = ok[int(np.argmin(d))]
    ruta = trazar(d8, fa + int(i[0]), ca + int(i[1]))

    rr = np.array([p[0] for p in ruta])
    cc = np.array([p[1] for p in ruta])
    xs = tr.c + (cc + 0.5) * tr.a
    ys = tr.f + (rr + 0.5) * tr.e

    filas = [{"estacion": "INJ", "orden": 0, "lon": float(iny["lon"]),
              "lat": float(iny["lat"]), "fil": int(rr[0]), "col": int(cc[0]),
              "lon_snap": float(xs[0]), "lat_snap": float(ys[0]),
              "dist_ruta_m": 0.0, "area_km2": float(aca[rr[0], cc[0]])}]
    for _, r in g.iterrows():
        dx = (xs - r["lon"]) * 111_320.0 * math.cos(math.radians(r["lat"]))
        dy = (ys - r["lat"]) * 111_320.0
        dist = np.hypot(dx, dy)
        j = int(np.argmin(dist))
        filas.append({"estacion": r["estacion"], "orden": int(r["orden"]),
                      "lon": float(r["lon"]), "lat": float(r["lat"]),
                      "fil": int(rr[j]), "col": int(cc[j]),
                      "lon_snap": float(xs[j]), "lat_snap": float(ys[j]),
                      "dist_ruta_m": float(dist[j]),
                      "area_km2": float(aca[rr[j], cc[j]])})
    return pd.DataFrame(filas)


# ===========================================================================
# 4. DELINEACION
# ===========================================================================
def resolver(exp_id, g, vrt_dir, vrt_aca, res):
    """Delinea la cuenca del ultimo BTC, verificando contra ACA."""
    u = g.sort_values("orden").iloc[-1]
    objetivo = aca_en_punto(vrt_aca, float(u["lon"]), float(u["lat"]))
    lado = 1.5 * math.sqrt(max(objetivo, 1.0)) / 111.0

    # La ventana CUBRE todos los puntos: los del Antietam abarcan 0.12 grados
    # y una ventana centrada en su media dejaba fuera la inyeccion.
    bbox = [g.lon.min() - lado, g.lat.min() - lado,
            g.lon.max() + lado, g.lat.max() + lado]

    a_iny = aca_en_punto(vrt_aca, float(g.iloc[0]["lon"]),
                         float(g.iloc[0]["lat"]))
    aviso = ""
    if a_iny > 0 and objetivo / a_iny > AVISO_DESPROPORCION:
        aviso = (f"  [!] {objetivo/a_iny:,.0f}x el area de la inyeccion "
                 f"({a_iny:,.1f} km2): revisa las coordenadas")
    print(f"    objetivo {objetivo:,.1f} km2{aviso}", flush=True)

    for intento in range(1, MAX_INTENTOS + 1):
        n = ((bbox[2] - bbox[0]) / res) * ((bbox[3] - bbox[1]) / res)
        gb = n * 5 / 1e9
        if gb > RAM_GB:
            print(f"    ventana {n/1e6:,.0f} M celdas (~{gb:.0f} GB) supera "
                  f"el presupuesto de {RAM_GB} GB")
            return None
        print(f"    intento {intento}: {bbox[2]-bbox[0]:.2f} x "
              f"{bbox[3]-bbox[1]:.2f} grados, {n/1e6:,.0f} M celdas "
              f"(~{gb:.1f} GB)", flush=True)

        bbox = recortar_a_raster(vrt_dir, bbox)
        d8, tr, crs = leer_ventana(vrt_dir, bbox)
        aca, _, _ = leer_ventana(vrt_aca, bbox)

        # Umbral adaptativo: los arroyos de Stringer miden 3.6-5.4 km2 y con
        # el umbral de 10 no existen como cauce.
        mejor = None
        for umb in UMBRALES:
            r = enganchar(g, aca, d8, tr, umb)
            if r is None:
                continue
            mono = r.sort_values("orden").area_km2.is_monotonic_increasing
            if mejor is None or (mono, -r.dist_ruta_m.max()) > mejor[0]:
                mejor = ((mono, -r.dist_ruta_m.max()), umb, r)
            if mono and r.dist_ruta_m.max() < TOL_RUTA_M:
                break
        if mejor is None:
            print("      sin cauce cerca de la inyeccion")
            return None
        _, umbral, r = mejor

        vf = ViewFinder(affine=tr, shape=d8.shape, crs=crs)
        fdir = Raster(d8, viewfinder=vf)
        grid = Grid.from_raster(fdir, data_name="flowdir")
        fin = r.sort_values("orden").iloc[-1]
        catch = grid.catchment(x=int(fin["col"]), y=int(fin["fil"]), fdir=fdir,
                               dirmap=DIRMAP, xytype="index", snap="center")
        m = np.asarray(catch, dtype=bool)

        lat_f = tr.f + (np.arange(m.shape[0]) + 0.5) * tr.e
        area = float((m.sum(axis=1) * np.cos(np.radians(lat_f))).sum()
                     * (res * 111_320.0) ** 2 / 1e6)
        razon = area / fin["area_km2"] if fin["area_km2"] else np.nan
        bordes = {"O": m[:, 0].any(), "E": m[:, -1].any(),
                  "S": m[-1].any(), "N": m[0].any()}
        print(f"      umbral {umbral} | {area:,.1f} km2 vs ACA "
              f"{fin['area_km2']:,.1f} (x{razon:.2f}) | bordes: "
              f"{[k for k, v in bordes.items() if v] or 'ninguno'}")

        # El cierre se decide por la RAZON, no por el borde: la lectura
        # rellena con ceros donde no hay datos y la cuenca puede quedar
        # cortada sin tocar ningun borde.
        if 0.9 < razon < 1.1:
            return {"exp_id": exp_id, "area_delineada_km2": area,
                    "area_aca_km2": float(fin["area_km2"]), "razon": razon,
                    "ok": True, "umbral": umbral, "celdas": int(m.sum()),
                    "intentos": intento, "monotona": bool(
                        r.sort_values("orden").area_km2.is_monotonic_increasing),
                    "dist_ruta_max_m": float(r.dist_ruta_m.max()),
                    "mask": m, "transform": tr, "crs": crs,
                    "puntos": r.assign(exp_id=exp_id, rio=g.iloc[0]["rio"])}

        crece = max(lado, 0.5)
        if any(bordes.values()):
            if bordes["O"]:
                bbox[0] -= crece
            if bordes["E"]:
                bbox[2] += crece
            if bordes["S"]:
                bbox[1] -= crece
            if bordes["N"]:
                bbox[3] += crece
        else:
            bbox[0] -= crece; bbox[1] -= crece
            bbox[2] += crece; bbox[3] += crece
    print("    no cerro tras todas las expansiones")
    return None


def guardar_tif(res):
    """Recorta la mascara a su bounding box y la guarda."""
    m, tr, crs = res["mask"], res["transform"], res["crs"]
    f, c = np.where(m)
    f0, f1, c0, c1 = int(f.min()), int(f.max()), int(c.min()), int(c.max())
    h, w = f1 - f0 + 1, c1 - c0 + 1
    t2 = rasterio.windows.transform(
        rasterio.windows.Window(c0, f0, w, h), tr)
    (OUT / "cuencas").mkdir(parents=True, exist_ok=True)
    p = OUT / "cuencas" / f"{res['exp_id']}.tif"
    with rasterio.open(p, "w", driver="GTiff", height=h, width=w, count=1,
                       dtype="uint8", crs=crs, transform=t2, nodata=0,
                       compress="lzw") as dst:
        dst.write(m[f0:f1 + 1, c0:c1 + 1].astype("uint8"), 1)
    return str(p)


# ===========================================================================
# 5. EXPORTACION PARA EARTH ENGINE
# ===========================================================================
def exportar_poligonos(e):
    """Un solo shapefile con todas las cuencas.

    Para GEE es mucho mas practico que subir 56 rasters: un asset de tabla
    de unos MB en vez de gigabytes. Y PRISM tiene celdas de 800 m o 4 km, asi
    que el detalle de 30 m no lo aprovecha el promedio zonal.
    """
    try:
        import geopandas as gpd
        from rasterio import features
        from shapely.geometry import shape
    except ImportError:
        print("  (sin geopandas: no se exportan poligonos)")
        return
    filas = []
    for x in e.itertuples():
        if not getattr(x, "tif", None) or not Path(x.tif).exists():
            continue
        with rasterio.open(x.tif) as src:
            m = src.read(1).astype(bool)
            polis = [shape(g) for g, v in features.shapes(
                m.astype("uint8"), mask=m, transform=src.transform) if v == 1]
        if polis:
            filas.append({"exp_id": x.exp_id, "rio": x.rio,
                          "area_km2": float(x.area_delineada_km2),
                          "geometry": gpd.GeoDataFrame(
                              geometry=polis,
                              crs=4326).dissolve().geometry.iloc[0]})
    if filas:
        gdf = gpd.GeoDataFrame(filas, crs=4326)
        gdf.to_file(OUT / "cuencas.shp")
        gdf.to_file(OUT / "cuencas.geojson", driver="GeoJSON")
        print(f"\n{len(gdf)} poligonos -> {OUT / 'cuencas.shp'}  (subir a GEE)")


# ===========================================================================
# 6. ORQUESTADOR
# ===========================================================================
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    vrt_dir = construir_vrt(DIR_TILES, OUT / "vrt" / "DIR.vrt")
    vrt_aca = construir_vrt(ACA_TILES, OUT / "vrt" / "ACA.vrt")
    with rasterio.open(vrt_dir) as s:
        res = abs(s.transform.a)

    p = leer_puntos()
    objetivo = SOLO or sorted(p.exp_id.unique())
    print(f"\n{len(p)} puntos, {len(objetivo)} experimentos a procesar\n")

    hechos, puntos = [], []
    for i, exp_id in enumerate(objetivo, 1):
        g = p[p.exp_id == exp_id]
        if g.empty:
            print(f"  {exp_id}: no esta en el CSV")
            continue
        print(f"=== [{i}/{len(objetivo)}] {exp_id}  ({g.iloc[0]['rio']}) ===",
              flush=True)
        try:
            r = resolver(exp_id, g, vrt_dir, vrt_aca, res)
        except Exception as e:                                    # noqa: BLE001
            # Un fallo no puede tumbar la corrida ni perder lo ya hecho.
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

        # Guardado incremental: si algo revienta, no se pierde lo anterior.
        pd.DataFrame(hechos).to_csv(OUT / "cuencas.csv", index=False)
        pd.concat(puntos, ignore_index=True).to_csv(
            OUT / "areas.csv", index=False)

    if not hechos:
        print("\nno se resolvio ninguna cuenca")
        return
    e = pd.DataFrame(hechos)
    a = pd.concat(puntos, ignore_index=True)
    exportar_poligonos(e)
    informe(a, e, objetivo)


def informe(a, e, objetivo):
    print("\n" + "=" * 70)
    print(f"  puntos con area   : {int(a.area_km2.notna().sum())}/{len(a)}")
    print(f"  cuencas resueltas : {len(e)}/{len(objetivo)}")
    print(f"  cuadran con ACA   : {int(e.ok.sum())}/{len(e)}")
    print(f"  monotonas         : {int(e.monotona.sum())}/{len(e)}")
    if (e.intentos > 1).any():
        print(f"  necesitaron ampliar la ventana: {int((e.intentos > 1).sum())}")
    if (e.umbral < 10).any():
        print(f"  necesitaron bajar el umbral   : {int((e.umbral < 10).sum())}")

    lejos = e[e.dist_ruta_max_m > TOL_RUTA_M]
    if len(lejos):
        print(f"\n  {len(lejos)} con algun BTC lejos de la trayectoria "
              "(coordenadas sospechosas):")
        for x in lejos.itertuples():
            print(f"    {x.exp_id:18} {x.dist_ruta_max_m:,.0f} m")

    faltan = sorted(set(objetivo) - set(e.exp_id))
    if faltan:
        print(f"\n  sin resolver ({len(faltan)}): {faltan}")
        print("  Para cuencas de mas de ~200,000 km2 no hay ventana viable a")
        print("  1 arcsegundo: usa HydroBASINS, que ya esta en Earth Engine")
        print("  como WWF/HydroSHEDS/v1/Basins.")

    ant = a[(a.exp_id == "ANT_52769_S") & (a.estacion == "INJ")]
    if len(ant):
        print(f"\n  control Antietam inyeccion: {ant.area_km2.iloc[0]:,.1f} km2"
              "   (esperado ~242)")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()