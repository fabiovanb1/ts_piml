#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
extract_trazadores.py
=============================================================================
Extraccion automatica de principio a fin. Entra Final_Location.csv y los
TIFF de HydroSHEDS v2; salen areas, cuencas y pendientes.

    python extract_trazadores.py --csv Final_Location.csv \
        --aca ACA.tif --dir DIR.tif [--dem DEM.tif] [--out salida]

SALIDAS
-------
    salida/puntos.csv          un renglon por punto, con area acumulada
    salida/experimentos.csv    un renglon por experimento
    salida/cuencas/EXP.tif     mascara 0/1 de la cuenca del ultimo BTC
    salida/cuencas.gpkg        los mismos poligonos, en vector
    salida/manifiesto.csv      indice para subir a Earth Engine
    salida/alertas.csv         puntos que hay que revisar a mano

=============================================================================
ENGANCHE POR TRAYECTORIA
=============================================================================
Los puntos de un experimento estan sobre la MISMA linea de flujo: el trazador
se suelta una vez y pasa por las estaciones en orden. Por eso NO se engancha
cada punto al cauce mas cercano, sino:

    1. la inyeccion se engancha a una celda de cauce
    2. se traza la ruta aguas abajo con D8 hasta el sumidero
    3. cada BTC se engancha a la celda mas cercana DE ESA RUTA

Enganchar punto por punto al cauce mas cercano es lo que llevo dos estaciones
de Difficult Run al Potomac, que pasaba a 0.2 m: 14,962 km2 en vez de 150.
Con enganche por trayectoria eso es imposible, y si un BTC queda lejos de la
ruta se avisa en vez de devolver un numero plausible y falso.

Efecto util: el area crece de forma monotona aguas abajo por construccion.

=============================================================================
SOBRE LOS TIFF DE CUENCA Y EARTH ENGINE
=============================================================================
Se escribe la mascara en EPSG:4326, uint8, LZW, recortada al area de la
cuenca. Para cuencas enormes se remuestrea automaticamente: la del
Mississippi a 1 arcsegundo serian miles de millones de celdas, imposible de
subir. La resolucion efectiva de cada archivo queda en el manifiesto.

Tambien se escriben los poligonos en cuencas.gpkg. Para extraer PRISM en GEE
el vector suele convenir mas: PRISM tiene 800 m o 4 km de celda, asi que una
mascara de 30 m aporta un detalle que el promedio zonal no va a usar, y un
asset de tabla pesa mucho menos que uno de imagen.
=============================================================================
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "2026-09-04  extraccion completa desde CSV crudo"

# ===========================================================================
# RUTAS - EDITA SOLO ESTAS CINCO LINEAS
# ===========================================================================
# Se usan BARRAS NORMALES a proposito: pathlib las entiende igual en Windows
# que en Linux, y asi se evita el problema de que "\temp" o "\nuevo" se lean
# como tabulador y salto de linea. Si prefieres barras invertidas, ponles el
# prefijo r"..." delante.
#
# Las rutas relativas se resuelven contra el directorio actual, su padre, y
# la carpeta del propio .py: da igual si lanzas desde ts_piml o desde
# ts_piml/notebooks. Si prefieres no pensar en eso, pon rutas absolutas.
#
# Son los valores POR DEFECTO; se pueden sobrescribir con --csv, --aca,
# --dir, --dem y --out.

RUTA_CSV = Path("data/raw/PINN_data/Final_Location.csv")
RUTA_ACA = Path("data/raw/DEM/ACA.tif")   # area acumulada, km2
RUTA_DIR = Path("data/raw/DEM/DIR.tif")   # direccion de flujo D8
RUTA_DEM = None                             # o "data/raw/dem/DEM.tif"
RUTA_OUT = Path("data/processed/salida")
# ===========================================================================

# --- HydroSHEDS v2 D8 -> (dfila, dcolumna). La fila crece hacia el sur. ----
D8 = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1),
      16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}

UMBRAL_CAUCE_KM2 = 1.0      # ACA minima para considerar cauce
RADIO_SNAP_CELDAS = 10      # ventana de busqueda al enganchar la inyeccion
TOL_RUTA_M = 500.0          # aviso si un BTC queda mas lejos de la ruta
TOL_DEDUP_M = 30.0          # dos puntos mas cercanos que esto son el mismo
MAX_CELDAS_TIF = 40_000_000  # tope por TIFF; por encima se remuestrea

RENOMBRAR = {"Moncay river": "Monocacy River",
             "Monocay river": "Monocacy River",
             "Tickfau River": "Tickfaw River"}

def _resolver(p):
    """Encuentra el archivo aunque lances el script desde otra carpeta.

    Una ruta relativa se interpreta contra el directorio ACTUAL, no contra la
    ubicacion del .py. Lanzar desde ts_piml en vez de ts_piml\\notebooks hace
    que '..\\data' suba un nivel de mas. Aqui se prueban varias bases y se usa
    la primera que exista.
    """
    if p is None:
        return None
    p = Path(p)
    if p.is_absolute():
        return p
    aqui = Path(__file__).resolve().parent
    candidatas = [(b / p) for b in (Path.cwd(), Path.cwd().parent, aqui, aqui.parent)]
    limpia = Path(*[x for x in p.parts if x != ".."])
    candidatas += [(b / limpia) for b in (Path.cwd(), aqui)]
    for c in candidatas:
        if c.exists():
            return c.resolve()
    return p


RE_CODE = re.compile(r"^(?P<pre>.+?)\s+(?P<fecha>\d{1,2}-\d{1,2}-\d{2,4})\s+(?P<st>\S+)$")
RE_ST = re.compile(r"^(?P<serie>[A-Za-z]+)(?P<num>\d+)(?:-(?P<rep>\d+))?$")


# ===========================================================================
# 1. LECTURA DEL CSV
# ===========================================================================
def leer_csv(ruta: Path) -> pd.DataFrame:
    """Todas las rarezas del archivo fuente, resueltas aqui."""
    d = pd.read_csv(ruta, sep=";")
    d.columns = [c.strip() for c in d.columns]

    # RIVER solo viene en la primera fila de cada bloque.
    d["RIVER"] = d["RIVER"].replace("", np.nan).ffill().str.strip()
    d["RIVER"] = d["RIVER"].replace(RENOMBRAR)
    d["CODE"] = d["CODE"].str.strip()
    d["flag_fuente"] = d["CODE"].str.contains("!")
    code = d["CODE"].str.replace("!", "", regex=False).str.strip()

    m = code.apply(RE_CODE.match)
    if m.isna().any():
        raise ValueError(f"CODE sin parsear: {code[m.isna()].tolist()}")
    d["code_prefix"] = [x.group("pre") for x in m]
    d["station_code"] = [x.group("st") for x in m]

    # Anio de dos digitos: pd.to_datetime mapea '59' a 2059. Con datos de
    # 1959 a 2007 el pivote correcto es 50.
    def _fecha(s):
        mm, dd, yy = s.split("-")
        y = int(yy)
        if len(yy) == 2:
            y = 1900 + y if y >= 50 else 2000 + y
        return pd.Timestamp(year=y, month=int(mm), day=int(dd))
    d["date"] = [_fecha(x.group("fecha")) for x in m]

    # La estacion codifica SERIE + numero + replica. 'SA1' y 'SB1' del mismo
    # dia son DOS INYECCIONES distintas, no dos estaciones de la misma.
    st = d["station_code"].str.extract(RE_ST)
    if st["serie"].isna().any():
        raise ValueError(f"estaciones raras: "
                         f"{d.station_code[st.serie.isna()].tolist()}")
    d["serie"] = st["serie"]
    d["station_num"] = pd.to_numeric(st["num"])
    d["replica"] = pd.to_numeric(st["rep"])

    # El prefijo del CODE no sirve de identificador: 'MIS' es a la vez
    # Mississippi y Missouri, separados por 800 km.
    d["river_id"] = d["RIVER"].apply(
        lambda s: re.sub(r"[^A-Z0-9]+", "_", s.upper()).strip("_"))
    d["exp_id"] = (d.river_id + "_" + d.date.dt.strftime("%Y%m%d")
                   + "_" + d.serie)
    return d


def _hav_m(lat1, lon1, lat2, lon2):
    R = 6_371_000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2)
         * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(a))


def deduplicar(d: pd.DataFrame) -> dict:
    """Un identificador estable por punto fisico.

    El mismo punto digitalizado en campanas distintas difiere en el quinto
    decimal. Sin agrupar, cada uno contaria como ubicacion nueva.
    """
    pts = pd.concat([
        d[["river_id", "INJECTION LON", "INJECTION LAT"]].rename(
            columns={"INJECTION LON": "lon", "INJECTION LAT": "lat"}),
        d[["river_id", "BTC LON", "BTC LAT"]].rename(
            columns={"BTC LON": "lon", "BTC LAT": "lat"})], ignore_index=True)
    clave = {}
    for rid, g in pts.groupby("river_id"):
        centros = []
        for r in g.itertuples():
            for k, (cla, clo) in enumerate(centros):
                if _hav_m(r.lat, r.lon, cla, clo) <= TOL_DEDUP_M:
                    idx = k
                    break
            else:
                centros.append((r.lat, r.lon))
                idx = len(centros) - 1
            h = hashlib.md5(
                f"{rid}|{centros[idx][1]:.6f}|{centros[idx][0]:.6f}".encode()
            ).hexdigest()[:8]
            clave[(rid, round(r.lon, 6), round(r.lat, 6))] = f"{rid}-L{h}"
    return clave


# ===========================================================================
# 2. ENGANCHE Y TRAZADO
# ===========================================================================
def _ventana(src, lon, lat, radio):
    from rasterio.windows import Window
    r, c = src.index(lon, lat)
    r0, c0 = max(0, r - radio), max(0, c - radio)
    r1, c1 = min(src.height, r + radio + 1), min(src.width, c + radio + 1)
    w = Window(c0, r0, c1 - c0, r1 - r0)
    return src.read(1, window=w), (r0, c0)


def snap_inyeccion(asrc, lon, lat):
    """Celda de cauce mas cercana a la inyeccion.

    Se toma la MAS CERCANA entre las que superan el umbral, no la de mayor
    acumulacion: preferir la mayor arrastraria el punto al rio grande vecino,
    que es justo el error que se quiere evitar.
    """
    a, (r0, c0) = _ventana(asrc, lon, lat, RADIO_SNAP_CELDAS)
    rc, cc = asrc.index(lon, lat)
    ok = np.argwhere(a >= UMBRAL_CAUCE_KM2)
    if len(ok) == 0:
        return rc, cc, float("nan"), float("nan")
    d = np.hypot(ok[:, 0] - (rc - r0), ok[:, 1] - (cc - c0))
    i = ok[int(np.argmin(d))]
    res_m = abs(asrc.transform.a) * 111_320.0 * math.cos(math.radians(lat))
    return (r0 + int(i[0]), c0 + int(i[1]),
            float(a[i[0], i[1]]), float(d.min() * res_m))


def trazar_ruta(dsrc, r, c, max_pasos=2_000_000):
    """Camino aguas abajo siguiendo D8, leyendo por bloques."""
    from rasterio.windows import Window
    B = 2000
    ruta, vistos = [(r, c)], {(r, c)}
    blk, br0, bc0 = None, -1, -1
    for _ in range(max_pasos):
        if blk is None or not (br0 <= r < br0 + blk.shape[0]
                               and bc0 <= c < bc0 + blk.shape[1]):
            br0, bc0 = max(0, r - B // 2), max(0, c - B // 2)
            blk = dsrc.read(1, window=Window(
                bc0, br0, min(B, dsrc.width - bc0), min(B, dsrc.height - br0)))
        code = int(blk[r - br0, c - bc0])
        if code not in D8:
            break
        dr, dc = D8[code]
        r, c = r + dr, c + dc
        if not (0 <= r < dsrc.height and 0 <= c < dsrc.width) or (r, c) in vistos:
            break
        vistos.add((r, c))
        ruta.append((r, c))
    return ruta


def snap_en_ruta(ruta, transform, lon, lat):
    from rasterio.transform import xy
    rr = np.array([p[0] for p in ruta])
    cc = np.array([p[1] for p in ruta])
    xs, ys = xy(transform, rr, cc)
    dx = (np.asarray(xs) - lon) * 111_320.0 * math.cos(math.radians(lat))
    dy = (np.asarray(ys) - lat) * 111_320.0
    d = np.hypot(dx, dy)
    i = int(np.argmin(d))
    return int(rr[i]), int(cc[i]), float(d[i]), i


# ===========================================================================
# 3. CUENCA, TIFF Y PENDIENTE
# ===========================================================================
def cuenca(dsrc, r, c, area_km2, out_tif: Path, dem: Path | None) -> dict:
    """Delinea, escribe el TIFF de la mascara y devuelve el poligono."""
    import geopandas as gpd
    import pyflwdir
    import rasterio
    from rasterio import features
    from rasterio.windows import Window
    from shapely.geometry import shape

    if not np.isfinite(area_km2) or area_km2 <= 0:
        return {}
    res = abs(dsrc.transform.a)
    # Una cuenca de A km2 mide al menos sqrt(A) de lado; se toma margen.
    radio = int(3.0 * math.sqrt(area_km2) * 1000 / (res * 111_320.0)) + 50
    r0, c0 = max(0, r - radio), max(0, c - radio)
    h = min(dsrc.height - r0, 2 * radio + 1)
    w = min(dsrc.width - c0, 2 * radio + 1)
    d8 = dsrc.read(1, window=Window(c0, r0, w, h))
    tr = dsrc.window_transform(Window(c0, r0, w, h))

    flw = pyflwdir.from_array(d8, ftype="d8", transform=tr, latlon=True)
    idx = (r - r0) * w + (c - c0)
    mask = (flw.basins(idxs=np.array([idx])) > 0)

    info = {"cuenca_truncada": bool(mask[0].any() or mask[-1].any()
                                    or mask[:, 0].any() or mask[:, -1].any()),
            "area_delineada_km2": float(
                flw.upstream_area(unit="km2").flat[idx])}

    # Recorte al rectangulo minimo de la cuenca: sin esto el TIFF arrastra
    # una orla enorme de ceros.
    fil = np.where(mask.any(axis=1))[0]
    col = np.where(mask.any(axis=0))[0]
    sub = mask[fil[0]:fil[-1] + 1, col[0]:col[-1] + 1].astype("uint8")
    trs = rasterio.transform.Affine(
        tr.a, tr.b, tr.c + col[0] * tr.a, tr.d, tr.e, tr.f + fil[0] * tr.e)

    # Remuestreo si el archivo seria inmanejable. La cuenca del Mississippi a
    # 1 arcseg son miles de millones de celdas: no se puede subir a GEE.
    factor = 1
    while sub.size / (factor ** 2) > MAX_CELDAS_TIF:
        factor *= 2
    if factor > 1:
        sub = sub[::factor, ::factor]
        trs = rasterio.transform.Affine(trs.a * factor, trs.b, trs.c,
                                        trs.d, trs.e * factor, trs.f)
    info["tif_factor"] = factor
    info["tif_res_grados"] = abs(trs.a)
    info["tif_celdas"] = int(sub.size)

    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_tif, "w", driver="GTiff", height=sub.shape[0],
                       width=sub.shape[1], count=1, dtype="uint8",
                       crs="EPSG:4326", transform=trs, compress="LZW",
                       nodata=0, tiled=True) as dst:
        dst.write(sub, 1)
    info["tif"] = str(out_tif)

    polis = [shape(s) for s, v in features.shapes(
        mask.astype("uint8"), mask=mask, transform=tr) if v == 1]
    info["_geom"] = (gpd.GeoDataFrame(geometry=polis, crs=4326)
                     .dissolve().geometry.iloc[0] if polis else None)

    if dem is not None and Path(dem).exists() and info["_geom"] is not None:
        info.update(_pendiente(info["_geom"], dem))
    return info


def _pendiente(geom, dem: Path) -> dict:
    """Pendiente media de la cuenca.

    Si el DEM esta en grados no se puede derivar directo: el paso en x
    depende de la latitud. Se convierten ambos ejes a metros antes del
    gradiente. La pendiente media depende de la resolucion, asi que
    dem_res_m se reporta para poder declararla.
    """
    import geopandas as gpd
    import rasterio
    from rasterio.mask import mask as rmask

    g = gpd.GeoDataFrame(geometry=[geom], crs=4326)
    with rasterio.open(dem) as src:
        rec, tr = rmask(src, g.to_crs(src.crs).geometry, crop=True)
        nod, geo = src.nodata, src.crs.is_geographic
    z = rec[0].astype("float64")
    if nod is not None:
        z[z == nod] = np.nan
    if np.isnan(z).all():
        return {}
    lat_c = g.geometry.centroid.y.iloc[0]
    if geo:
        py = abs(tr.e) * 111_320.0
        px = abs(tr.a) * 111_320.0 * math.cos(math.radians(lat_c))
    else:
        py, px = abs(tr.e), abs(tr.a)
    dzdy, dzdx = np.gradient(z, py, px)
    gr = np.hypot(dzdx, dzdy)
    return {"pend_cuenca_pct": float(np.nanmean(gr) * 100),
            "pend_cuenca_deg": float(np.nanmean(np.degrees(np.arctan(gr)))),
            "elev_media_m": float(np.nanmean(z)),
            "relieve_m": float(np.nanmax(z) - np.nanmin(z)),
            "dem_res_m": float(px)}


# ===========================================================================
# 4. ORQUESTADOR
# ===========================================================================
def procesar(csv: Path, aca: Path, dirf: Path, dem: Path | None,
             out: Path) -> None:
    import geopandas as gpd
    import rasterio

    print(f"extract_trazadores  VERSION {VERSION}")
    d = leer_csv(csv)
    clave = deduplicar(d)
    print(f">> {len(d)} observaciones, {d.exp_id.nunique()} experimentos, "
          f"{d.river_id.nunique()} rios")

    out.mkdir(parents=True, exist_ok=True)
    puntos, exps, geoms = [], [], []

    with rasterio.open(aca) as asrc, rasterio.open(dirf) as dsrc:
        for exp_id, g in d.groupby("exp_id"):
            g = g.sort_values("station_num")
            f0 = g.iloc[0]
            ilon, ilat = float(f0["INJECTION LON"]), float(f0["INJECTION LAT"])
            print(f"  {exp_id}  ({len(g)} estaciones)", flush=True)

            ri, ci, a_iny, d_iny = snap_inyeccion(asrc, ilon, ilat)
            ruta = trazar_ruta(dsrc, ri, ci)
            puntos.append({
                "exp_id": exp_id, "river_id": f0.river_id,
                "river_name": f0.RIVER, "date": f0.date, "rol": "inj",
                "station_code": "INJ", "lon": ilon, "lat": ilat,
                "loc_id": clave.get((f0.river_id, round(ilon, 6), round(ilat, 6))),
                "area_km2": a_iny, "dist_snap_m": d_iny,
                "dist_ruta_m": 0.0, "paso_ruta": 0})

            ultimo = None
            for idx, r in g.iterrows():
                blon, blat = float(r["BTC LON"]), float(r["BTC LAT"])
                rb, cb, dist, paso = snap_en_ruta(ruta, dsrc.transform, blon, blat)
                a = float(asrc.read(1, window=rasterio.windows.Window(cb, rb, 1, 1))[0, 0])
                puntos.append({
                    "exp_id": exp_id, "river_id": r.river_id,
                    "river_name": r.RIVER, "date": r.date, "rol": "btc",
                    "station_code": r.station_code, "lon": blon, "lat": blat,
                    "loc_id": clave.get((r.river_id, round(blon, 6), round(blat, 6))),
                    "area_km2": a, "dist_snap_m": np.nan,
                    "dist_ruta_m": dist, "paso_ruta": paso})
                ultimo = (rb, cb, a, r.station_code)

            fila = {"exp_id": exp_id, "river_id": f0.river_id,
                    "river_name": f0.RIVER, "date": f0.date,
                    "n_estaciones": len(g), "area_inyeccion_km2": a_iny,
                    "celdas_ruta": len(ruta)}
            if ultimo:
                rb, cb, a, sc = ultimo
                fila.update({"station_final": sc, "area_final_km2": a})
                info = cuenca(dsrc, rb, cb, a, out / "cuencas" / f"{exp_id}.tif", dem)
                gm = info.pop("_geom", None)
                fila.update(info)
                if gm is not None:
                    geoms.append({"exp_id": exp_id, "geometry": gm})
            exps.append(fila)

    dp = pd.DataFrame(puntos)
    de = pd.DataFrame(exps)
    dp.to_csv(out / "puntos.csv", index=False)
    de.to_csv(out / "experimentos.csv", index=False)
    if geoms:
        gpd.GeoDataFrame(geoms, crs=4326).to_file(
            out / "cuencas.gpkg", layer="cuencas", driver="GPKG")

    # Manifiesto para Earth Engine
    if "tif" in de.columns:
        man = de[["exp_id", "river_name", "area_final_km2", "tif",
                  "tif_res_grados", "tif_celdas", "cuenca_truncada"]].copy()
        man.to_csv(out / "manifiesto.csv", index=False)

    al = dp[(dp.dist_ruta_m > TOL_RUTA_M) | dp.area_km2.isna()]
    al.to_csv(out / "alertas.csv", index=False)
    informe(dp, de, al, out)


def informe(dp, de, al, out) -> None:
    print("\n" + "=" * 74)
    print("RESULTADO")
    print("=" * 74)
    print(f"  puntos          : {len(dp)}   con area: {int(dp.area_km2.notna().sum())}")
    print(f"  experimentos    : {len(de)}")
    if "tif" in de.columns:
        print(f"  cuencas en TIFF : {int(de.tif.notna().sum())}")
    if "pend_cuenca_pct" in de.columns:
        print(f"  con pendiente   : {int(de.pend_cuenca_pct.notna().sum())}")
    print(f"\n  area km2: min {dp.area_km2.min():,.2f}  "
          f"mediana {dp.area_km2.median():,.1f}  max {dp.area_km2.max():,.0f}")

    malos = [e for e, g in dp.groupby("exp_id")
             if not g.sort_values("paso_ruta").area_km2.is_monotonic_increasing]
    print(f"\n  areas no monotonas: {len(malos)}  (deberia ser 0)")

    print(f"\n  ALERTAS: {len(al)} puntos -> {out / 'alertas.csv'}")
    if len(al):
        print("  BTC lejos de la trayectoria del trazador: o la inyeccion")
        print("  engancho mal, o las coordenadas son de otro cauce.")
        for r in al.head(12).itertuples():
            print(f"    {r.exp_id:32} {r.station_code:6} "
                  f"{r.dist_ruta_m:9,.0f} m")
    if "tif_factor" in de.columns:
        rem = de[de.tif_factor > 1]
        if len(rem):
            print(f"\n  {len(rem)} cuencas remuestreadas para el TIFF "
                  "(ver tif_res_grados en el manifiesto)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=RUTA_CSV)
    ap.add_argument("--aca", type=Path, default=RUTA_ACA)
    ap.add_argument("--dir", dest="dirf", type=Path, default=RUTA_DIR)
    ap.add_argument("--dem", type=Path, default=RUTA_DEM)
    ap.add_argument("--out", type=Path, default=RUTA_OUT)
    # parse_known_args y no parse_args: Jupyter inyecta --f=kernel.json en
    # sys.argv y argparse lo rechazaria con "unrecognized arguments".
    a, _ = ap.parse_known_args()

    a.csv, a.aca = _resolver(a.csv), _resolver(a.aca)
    a.dirf, a.dem = _resolver(a.dirf), _resolver(a.dem)
    faltan = [n for n, p in [("csv", a.csv), ("aca", a.aca), ("dir", a.dirf)]
              if not Path(p).exists()]
    if faltan:
        print("\nNo encuentro estos archivos:")
        for n in faltan:
            print(f"  --{n}  ->  {dict(csv=a.csv, aca=a.aca, dir=a.dirf)[n]}")
        print(f"\nDirectorio actual : {Path.cwd()}")
        print(f"Ubicacion del .py : {Path(__file__).resolve().parent}")
        print("Se probaron esas dos carpetas y sus padres.")
        print("Edita el bloque RUTAS al inicio del archivo, o pasalos por")
        print("linea de comandos.")
        raise SystemExit(1)

    procesar(a.csv, a.aca, a.dirf, a.dem, a.out)


if __name__ == "__main__":
    main()