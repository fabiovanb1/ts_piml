#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
completar_cuencas.py
====================
Solo las 24 cuencas que faltan. Las demas ya estan bien y no se tocan.

DOS IDEAS QUE RESUELVEN LO QUE FALTABA
--------------------------------------

1. UN VRT CON LOS 10 TILES, LEIDO POR VENTANA
   El problema de "la cuenca se sale al tile contiguo" desaparece: el VRT es
   un indice de unos KB que presenta los 10 tiles como un solo raster, y una
   lectura por ventana solo carga lo que pides aunque cruce fronteras. No se
   duplica nada en disco ni se carga nada de mas.

2. EXPANSION DIRECCIONAL
   Si la cuenca toca el borde IZQUIERDO de la ventana, se amplia solo hacia
   la izquierda. Una ventana cuadrada de 3*raiz(area) para el Red serian 20
   grados de lado (5,500 millones de celdas); expandiendo solo donde hace
   falta baja a una fraccion de eso.

Ademas:
  - umbral de cauce adaptativo, porque los arroyos de Stringer miden 3.6 a
    5.4 km2 y con el umbral de 10 km2 no existen como cauce
  - enganche por trayectoria: la inyeccion se engancha, se traza la ruta
    aguas abajo y cada BTC se engancha A ESA RUTA, con lo que el area crece
    de forma monotona por construccion

    python completar_cuencas.py
"""

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

# Antes de importar rasterio. GDAL fallo pidiendo 2 MB dentro de una lectura
# de 1.4 GB: no era falta de RAM sino su cache de bloques. Limitarla explicita
# hace las lecturas grandes mucho mas estables.
os.environ.setdefault("GDAL_CACHEMAX", "256")
os.environ.setdefault("VSI_CACHE", "FALSE")

import numpy as np
import pandas as pd
import rasterio
from pysheds.grid import Grid
from pysheds.view import Raster, ViewFinder


def raiz_proyecto():
    for base in (Path.cwd(), *Path.cwd().parents):
        if (base / "data").is_dir():
            return base
    return Path.cwd()


RAIZ = raiz_proyecto()
CSV = RAIZ / "data/raw/PINN_data/Final_Location.csv"
ACA_TILES = RAIZ / "data/raw/DEM/ACA"
DIR_TILES = RAIZ / "data/raw/DEM/DIR"
OUT = RAIZ / "data/processed/salida"

DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32)
UMBRALES = (10.0, 1.0, 0.1, 0.01)
RAM_GB = 8.0          # presupuesto para la ventana (DIR uint8 + ACA float32)
MAX_INTENTOS = 6      # expansiones direccionales antes de rendirse

# Los 24 que hay que rehacer. Vacio = detectarlos solo desde los CSV.
FALTANTES = [
    "ANT_52769_S", "ANT_32470_S", "ANT_81870_SA", "ANT_81870_SB",
    "MON_111467_SC", "MON_111467_SD", "MON_6768_SC", "MON_6768_SD",
    "MON_92568_S", "CON_5669_S", "CON_93069_S", "CON_43070_S",
    "DIF_62168_S",
    "STR_72506_S", "STR_72606_S", "STR_72706_S", "STR_72806_S",
    "AMI_102168_S", "MIS_091365_S",
    "RED_4771_S", "RED_41471_S", "RED_31372_S", "RED_61272_S",
    "MISS_111367_S",
]


# ---------------------------------------------------------------------------
# VRT de todos los tiles
# ---------------------------------------------------------------------------
def construir_vrt(carpeta, salida):
    """Indice que presenta todos los tiles como un solo raster.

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


# ---------------------------------------------------------------------------
def recortar_a_raster(ruta, bbox):
    """Ajusta el bbox a lo que el raster realmente cubre."""
    with rasterio.open(ruta) as s:
        b = s.bounds
    return [max(bbox[0], b.left), max(bbox[1], b.bottom),
            min(bbox[2], b.right), min(bbox[3], b.top)]


def leer_ventana(ruta, bbox):
    """Lee una ventana del VRT.

    SIN boundless=True: sobre un VRT de 180000x108000 esa opcion hace que
    GDAL construya un VRT intermedio carisimo y revienta con 'bad
    allocation' aunque solo pidas 210 millones de celdas. El bbox se recorta
    antes a los limites del raster, que es lo que boundless intentaba cubrir.

    Tampoco se fuerza el dtype: los datos ya vienen en el suyo, y castear
    provocaba 'overflow encountered in cast'.
    """
    with rasterio.open(ruta) as s:
        w = rasterio.windows.from_bounds(*bbox, s.transform).round_offsets().round_lengths()
        h, an = int(w.height), int(w.width)
        arr = np.empty((h, an), dtype=s.dtypes[0])
        # Por franjas de filas: pedirle a GDAL un bloque de 1.4 GB de golpe
        # agota su cache y falla. En franjas de 2000 filas no.
        paso = max(1, min(h, 2000))
        for f0 in range(0, h, paso):
            f1 = min(h, f0 + paso)
            sub = rasterio.windows.Window(w.col_off, w.row_off + f0, an, f1 - f0)
            arr[f0:f1] = s.read(1, window=sub)
        return arr, s.window_transform(w), s.crs


def celdas(bbox, res):
    return ((bbox[2] - bbox[0]) / res) * ((bbox[3] - bbox[1]) / res)


# ---------------------------------------------------------------------------
# Enganche por trayectoria
# ---------------------------------------------------------------------------
D8 = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1),
      16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}


def trazar(d8, f, c, maximo=3_000_000):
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
    """Inyeccion al cauce; cada BTC a la ruta de la inyeccion."""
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
    filas = []
    for k, (_, r) in enumerate(g.iterrows()):
        if k == 0:
            filas.append({"estacion": "INJ", "orden": 0,
                          "fil": int(rr[0]), "col": int(cc[0]),
                          "dist_ruta_m": 0.0, "area_km2": float(aca[rr[0], cc[0]])})
        dx = (xs - r["lon"]) * 111_320.0 * math.cos(math.radians(r["lat"]))
        dy = (ys - r["lat"]) * 111_320.0
        dist = np.hypot(dx, dy)
        j = int(np.argmin(dist))
        filas.append({"estacion": r["estacion"], "orden": int(r["orden"]),
                      "fil": int(rr[j]), "col": int(cc[j]),
                      "dist_ruta_m": float(dist[j]),
                      "area_km2": float(aca[rr[j], cc[j]])})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
def aca_en_punto(vrt_aca, lon, lat, radio=25):
    """Area acumulada en la celda de cauce mas cercana al punto."""
    with rasterio.open(vrt_aca) as s:
        f, c = s.index(lon, lat)
        w = rasterio.windows.Window(c - radio, f - radio,
                                    2 * radio + 1, 2 * radio + 1)
        a = s.read(1, window=w, boundless=True, fill_value=0)
    cen = np.array([radio, radio])
    for u in UMBRALES:
        ok = np.argwhere(a >= u)
        if len(ok):
            i = ok[int(np.argmin(np.hypot(*(ok - cen).T)))]
            return float(a[i[0], i[1]])
    return 1.0


def resolver(exp_id, g, vrt_dir, vrt_aca, res):
    """Delinea expandiendo la ventana SOLO por los bordes que toca."""
    u = g.sort_values("orden").iloc[-1]

    # El area objetivo se lee del propio ACA en el punto final. Fiarse de
    # areas.csv dejaba objetivo=1 km2 cuando la union fallaba, y con eso la
    # ventana salia de 0.03 grados: ni siquiera contenia la inyeccion.
    objetivo = float(u["area_km2"]) if np.isfinite(u.get("area_km2", np.nan)) \
        else aca_en_punto(vrt_aca, float(u["lon"]), float(u["lat"]))
    lado = 1.5 * math.sqrt(max(objetivo, 1.0)) / 111.0

    # La ventana tiene que CUBRIR TODOS los puntos del experimento, no
    # centrarse en su media: los puntos del Antietam abarcan 0.1 grados.
    bbox = [g.lon.min() - lado, g.lat.min() - lado,
            g.lon.max() + lado, g.lat.max() + lado]
    # Aviso cuando el area del punto final es desproporcionada respecto a
    # la de la inyeccion: senal de que ese punto engancho a otro rio. En
    # Difficult Run el ultimo BTC da 29,821 km2 (escala del Potomac) frente
    # a los ~150 km2 reales del arroyo.
    a_iny = aca_en_punto(vrt_aca, float(g.iloc[0]["lon"]), float(g.iloc[0]["lat"]))
    aviso = ""
    if a_iny > 0 and objetivo / a_iny > 20:
        aviso = (f"  [!] {objetivo/a_iny:,.0f}x el area de la inyeccion "
                 f"({a_iny:,.1f} km2): revisa las coordenadas")
    print(f"    objetivo {objetivo:,.1f} km2{aviso}", flush=True)

    for intento in range(1, MAX_INTENTOS + 1):
        n = celdas(bbox, res)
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
            if mono and r.dist_ruta_m.max() < 2000:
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
              f"{fin['area_km2']:,.1f} (x{razon:.2f}) | bordes tocados: "
              f"{[k for k, v in bordes.items() if v] or 'ninguno'}")

        # El criterio de cierre es la RAZON contra ACA, no que la mascara
        # toque el borde: la lectura rellena con ceros donde no hay datos, y
        # entonces la cuenca se corta SIN tocar ningun borde. ACA es la
        # referencia porque HydroSHEDS la calculo con esta misma DIR.
        cerrada = 0.9 < razon < 1.1
        if cerrada:
            return {"exp_id": exp_id, "area_delineada_km2": area,
                    "area_aca_km2": float(fin["area_km2"]), "razon": razon,
                    "ok": bool(0.9 < razon < 1.1), "umbral": umbral,
                    "celdas": int(m.sum()), "intentos": intento,
                    "mask": m, "transform": tr, "crs": crs,
                    "puntos": r.assign(exp_id=exp_id)}

        # Expandir. Si algun borde esta tocado, solo por ahi: para el Red,
        # cuya cuenca se va al oeste, eso evita una ventana cuadrada de 20
        # grados. Si no toca ninguno pero el area no cuadra, los datos se
        # acabaron antes del borde y hay que crecer por los cuatro lados.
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


def guardar(res):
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


# ---------------------------------------------------------------------------
def leer_puntos():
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    vrt_dir = construir_vrt(DIR_TILES, OUT / "vrt" / "DIR.vrt")
    vrt_aca = construir_vrt(ACA_TILES, OUT / "vrt" / "ACA.vrt")
    with rasterio.open(vrt_dir) as s:
        res = abs(s.transform.a)

    p = leer_puntos()
    # El area de ACA para dimensionar la ventana sale de la corrida anterior.
    ant = OUT / "areas.csv"
    if ant.exists():
        a = pd.read_csv(ant)[["exp_id", "estacion", "area_km2"]]
        p = p.merge(a, on=["exp_id", "estacion"], how="left")
    else:
        p["area_km2"] = np.nan

    objetivo = FALTANTES or sorted(p.exp_id.unique())
    print(f"\n{len(objetivo)} experimentos a completar\n")

    hechos, puntos = [], []
    for exp_id in objetivo:
        g = p[p.exp_id == exp_id]
        if g.empty:
            print(f"  {exp_id}: no esta en el CSV")
            continue
        print(f"=== {exp_id}  ({g.iloc[0]['rio']}) ===", flush=True)
        try:
            r = resolver(exp_id, g, vrt_dir, vrt_aca, res)
        except Exception as e:                                    # noqa: BLE001
            # Un fallo no puede tumbar la corrida: antes DIF se llevo por
            # delante los 11 experimentos siguientes Y los 12 ya resueltos.
            print(f"    FALLO: {type(e).__name__}: {str(e)[:150]}")
            continue
        if r is None:
            continue
        r["tif"] = guardar(r)
        puntos.append(r.pop("puntos"))
        r.pop("mask"); r.pop("transform"); r.pop("crs")
        r["rio"] = g.iloc[0]["rio"]
        hechos.append(r)

        # Guardar despues de CADA experimento, no al final.
        pd.DataFrame(hechos).to_csv(OUT / "cuencas_completadas.csv", index=False)
        pd.concat(puntos, ignore_index=True).to_csv(
            OUT / "areas_completadas.csv", index=False)

    if hechos:
        e = pd.DataFrame(hechos)
        e.to_csv(OUT / "cuencas_completadas.csv", index=False)
        pd.concat(puntos, ignore_index=True).to_csv(
            OUT / "areas_completadas.csv", index=False)
        print(f"\n{int(e.ok.sum())}/{len(e)} cuadran con ACA")
        for x in e[~e.ok].itertuples():
            print(f"  revisar: {x.exp_id:16} x{x.razon:.2f}")
        print(f"\n-> {OUT / 'cuencas_completadas.csv'}")
    faltan = set(objetivo) - {h["exp_id"] for h in hechos}
    if faltan:
        print(f"\nsin resolver ({len(faltan)}): {sorted(faltan)}")


if __name__ == "__main__":
    main()