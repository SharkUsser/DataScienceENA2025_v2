import json
import math
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="Perfil Productivo Regional | ENA",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

UNIT = ["ANIO", "CCDD", "NSEGM", "ID_PROD", "UA"]
PRODUCER = ["CCDD", "CCPP", "CCDI", "NSEGM", "ID_PROD"]
BASE_FIELDS = [
    "ANIO", "CCDD", "CCPP", "CCDI", "NSEGM", "ID_PROD", "UA",
    "NOMBREDD", "NOMBREPV", "P204_COD", "P204_NOM", "P219_EQUIV_KG",
    "LATITUD", "LONGITUD", "P206_INI_ANIO", "P206_INI_MES",
]

HARVEST_YEAR = 2025
PLOT_H = 540
TABLE_H = 560
MAX_TABLE_ROWS = 20000
LABEL_SWITCH_ZOOM = 5.4

DEPT_LABEL_SIZE = 16
PROV_LABEL_SIZE = 10

MAP_FONT = "Glass Antiqua Regular"
CHART_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"]}
MAP_CONFIG = {**CHART_CONFIG, "scrollZoom": True}

HERE = Path(__file__).resolve().parent
DATA = next(
    (p for p in (HERE / "data", HERE.parent / "data", Path.cwd().resolve() / "data")
     if (p / "interim" / "03_CAP200AB.parquet").exists()),
    HERE / "data",
)
COVER_PATH = DATA / "interim" / "01_CARATULA.parquet"
CROPS_PATH = DATA / "interim" / "03_CAP200AB.parquet"
PROV_GEO_PATH = DATA / "raw" / "LIM_PROVINCIAL_PERU_MIN.json"
DEPT_GEO_PATH = DATA / "raw" / "LIM_DEPARTAMENTAL_PERU_MIN.json"


def load_theme():
    """Read active light/dark palette tokens from Streamlit's config.toml."""
    candidates = [
        HERE / ".streamlit" / "config.toml",
        HERE.parent / ".streamlit" / "config.toml",
        Path.cwd() / ".streamlit" / "config.toml",
        Path.home() / ".streamlit" / "config.toml",
    ]
    theme_cfg = {}
    for path in candidates:
        if path.exists():
            with open(path, "rb") as file:
                theme_cfg = tomllib.load(file).get("theme", {})
            break
    mode = st.context.theme.type or theme_cfg.get("base", "light")
    return theme_cfg.get("dark" if mode == "dark" else "light", {})


def clean_text(series):
    return (
        series.astype("string")
        .str.replace("Ã‘", "Ñ", regex=False)
        .str.replace("Ã±", "ñ", regex=False)
        .str.strip()
    )


@st.cache_resource(show_spinner="Cargando información de la ENA...")
def load_data():
    import pyarrow.parquet as pq

    if not CROPS_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró {CROPS_PATH}. Verifica que la carpeta data/interim exista."
        )

    available = set(pq.read_schema(CROPS_PATH).names)
    crops = pd.read_parquet(CROPS_PATH, columns=[c for c in BASE_FIELDS if c in available])

    geo_warning = None
    missing_coords = [c for c in ("LATITUD", "LONGITUD") if c not in crops.columns]
    if missing_coords:
        try:
            cover = pd.read_parquet(COVER_PATH, columns=UNIT + missing_coords)
            crops = crops.merge(
                cover.dropna(subset=UNIT), on=UNIT, how="left", validate="many_to_one"
            )
        except Exception as error:
            geo_warning = f"No se pudieron cargar las coordenadas: {error}"

    out = pd.DataFrame(index=crops.index)
    out["ANIO"] = pd.to_numeric(crops["ANIO"], errors="coerce").astype("Int16")
    out["Departamento"] = (
        clean_text(crops["NOMBREDD"]).str.title().replace({
            "Junin": "Junín", "San Martin": "San Martín", "Ancash": "Áncash",
            "Huanuco": "Huánuco", "Apurimac": "Apurímac",
        }).astype("category")
    )
    out["Provincia"] = (
        clean_text(crops["NOMBREPV"]).str.title().astype("category")
        if "NOMBREPV" in crops.columns
        else pd.Categorical(["Sin provincia"] * len(crops))
    )
    out["Cultivo"] = clean_text(crops["P204_NOM"]).str.capitalize().astype("category")
    if "P204_COD" in crops.columns:
        out["P204_COD"] = crops["P204_COD"]
    out["kg"] = (
        pd.to_numeric(crops["P219_EQUIV_KG"], errors="coerce")
        if "P219_EQUIV_KG" in crops.columns
        else np.nan
    )

    if {"CCDD", "CCPP"}.issubset(crops.columns):
        ubigeo_num = (
            pd.to_numeric(crops["CCDD"], errors="coerce") * 100
            + pd.to_numeric(crops["CCPP"], errors="coerce")
        ).astype("Int64")
        out["ubigeo"] = ubigeo_num.astype("string").str.zfill(4).astype("category")
    else:
        out["ubigeo"] = pd.Categorical([None] * len(crops))

    prod_cols = [c for c in PRODUCER if c in crops.columns]
    if prod_cols:
        key = crops.groupby(prod_cols, sort=False, dropna=True).ngroup()
        out["_prod"] = pd.to_numeric(key, errors="coerce").fillna(-1).astype("int32")
    else:
        out["_prod"] = np.int32(-1)

    if {"P206_INI_ANIO", "P206_INI_MES"}.issubset(crops.columns):
        month = pd.to_numeric(crops["P206_INI_MES"], errors="coerce")
        year = pd.to_numeric(crops["P206_INI_ANIO"], errors="coerce")
        valid = out["ANIO"].eq(HARVEST_YEAR) & year.eq(HARVEST_YEAR) & month.isin(range(1, 13))
        out["Mes_cosecha"] = month.where(valid).astype("Int8")
    else:
        out["Mes_cosecha"] = pd.Series(pd.NA, index=crops.index, dtype="Int8")

    for col in ("LATITUD", "LONGITUD"):
        out[col] = (
            pd.to_numeric(crops[col], errors="coerce").astype("float32")
            if col in crops.columns
            else np.float32("nan")
        )

    territory = (
        out.dropna(subset=["ubigeo"])
        .groupby("ubigeo", observed=True)[["Provincia", "Departamento"]]
        .first()
    )
    names = {
        "prov": {str(k): str(v) for k, v in territory["Provincia"].items()},
        "dep": {str(k)[:2]: str(v) for k, v in territory["Departamento"].items()},
    }
    return out, geo_warning, names


def geom_info(geometry):
    """Return bounding box and main polygon centroid for a GeoJSON geometry."""
    if not geometry:
        return None
    kind, coords = geometry.get("type"), geometry.get("coordinates") or []
    outers = (
        [coords[0]] if kind == "Polygon" and coords
        else [p[0] for p in coords if p] if kind == "MultiPolygon"
        else []
    )
    outers = [ring for ring in outers if len(ring) >= 3]
    if not outers:
        return None
    xs = [p[0] for ring in outers for p in ring]
    ys = [p[1] for ring in outers for p in ring]
    main = max(outers, key=len)
    center = (sum(p[0] for p in main) / len(main), sum(p[1] for p in main) / len(main))
    return (min(xs), min(ys), max(xs), max(ys)), center


@st.cache_resource(show_spinner="Preparando mapa...")
def load_geo():
    if not PROV_GEO_PATH.exists():
        return None
    with open(PROV_GEO_PATH, "r", encoding="utf-8") as file:
        prov_raw = json.load(file)

    features, bbox, prov_points = {}, {}, {}
    for feature in prov_raw.get("features", []):
        idprov = str((feature.get("properties") or {}).get("IDPROV", "")).strip().zfill(4)
        info = geom_info(feature.get("geometry"))
        if not idprov or info is None:
            continue
        features[idprov] = {
            "type": "Feature",
            "properties": {"IDPROV": idprov},
            "geometry": feature["geometry"],
        }
        bbox[idprov], prov_points[idprov] = info

    dept_geo, dept_points = None, {}
    if DEPT_GEO_PATH.exists():
        with open(DEPT_GEO_PATH, "r", encoding="utf-8") as file:
            dept_geo = json.load(file)
        for feature in dept_geo.get("features", []):
            ccdd = str((feature.get("properties") or {}).get("CCDD", "")).strip().zfill(2)
            info = geom_info(feature.get("geometry"))
            if ccdd and info is not None:
                dept_points[ccdd] = info[1]

    return {
        "features": features,
        "bbox": bbox,
        "prov_points": prov_points,
        "dept_points": dept_points,
        "dept_geo": dept_geo,
    }


def fit_view(bounds, width_px=820, height_px=PLOT_H):
    west, south, east, north = bounds
    lon_span = max(east - west, 0.05)
    lat_span = max(north - south, 0.05)
    mid_lat = (north + south) / 2
    z_lon = math.log2(360 * width_px / (512 * lon_span * 1.15))
    z_lat = math.log2(360 * height_px * math.cos(math.radians(mid_lat)) / (512 * lat_span * 1.15))
    return {"lon": (east + west) / 2, "lat": mid_lat}, max(3.0, min(10.0, z_lon, z_lat))


def label_layer(points, size, color, **zoom_limits):
    return dict(
        sourcetype="geojson",
        source={
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": name},
                    "geometry": {"type": "Point", "coordinates": [lon, lat]},
                }
                for name, (lon, lat) in points
            ],
        },
        type="symbol",
        symbol=dict(
            text="{name}",
            textposition="middle center",
            textfont=dict(size=size, color=color, family=MAP_FONT),
        ),
        **zoom_limits,
    )


def show(fig, key, empty_msg="", config=CHART_CONFIG):
    if fig is None:
        st.info(empty_msg)
        return
    fig.update_layout(height=PLOT_H)
    st.plotly_chart(fig, key=key, width="stretch", theme="streamlit", config=config)


def create_province_map(frame, names, theme, show_points=True):
    geo = load_geo()
    if geo is None or frame.empty:
        return None

    counts = frame["ubigeo"].value_counts()
    counts = counts[counts > 0]
    ids = [str(i) for i in counts.index if str(i) in geo["features"]]
    if not ids:
        return None

    territory = pd.DataFrame({
        "ubigeo": ids,
        "Registros": [int(counts[i]) for i in ids],
        "Provincia": [names["prov"].get(i, i) for i in ids],
        "Departamento": [names["dep"].get(i[:2], "") for i in ids],
    })
    boxes = [geo["bbox"][i] for i in ids]
    center, zoom = fit_view((
        min(b[0] for b in boxes), min(b[1] for b in boxes),
        max(b[2] for b in boxes), max(b[3] for b in boxes),
    ))

    seq = theme.get("chartSequentialColors", ["#FBEEE4", "#C2410C", "#5F1F05"])
    cat = theme.get("chartCategoricalColors", ["#C2410C", "#008A7B"])
    text_color = theme.get("textColor", "#1F1A14")
    muted_text = theme.get("codeTextColor", text_color)
    border_color = theme.get("grayColor", "#7A7268")
    map_bg = theme.get("secondaryBackgroundColor", "#F2EDE3")

    fig = go.Figure(go.Choroplethmap(
        geojson={"type": "FeatureCollection", "features": [geo["features"][i] for i in ids]},
        locations=territory["ubigeo"],
        z=territory["Registros"],
        featureidkey="properties.IDPROV",
        colorscale=[[i / (len(seq) - 1), color] for i, color in enumerate(seq)],
        marker=dict(opacity=0.88, line=dict(width=0.7, color=border_color)),
        customdata=territory[["Provincia", "Departamento"]].to_numpy(),
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Registros: %{z:,}<extra></extra>",
        colorbar=dict(
            title=dict(text="Registros", side="top", font=dict(size=11, color=text_color)),
            orientation="h", x=0.012, y=0.03, xanchor="left", yanchor="bottom",
            len=0.28, thickness=10, tickfont=dict(size=10, color=text_color),
        ),
        textfont=dict(family=MAP_FONT),
    ))

    if show_points:
        points = (
            frame[["LATITUD", "LONGITUD"]].dropna().round(3)
            .value_counts().reset_index(name="Registros")
        )
        if not points.empty:
            fig.add_trace(go.Scattermap(
                lat=points["LATITUD"], lon=points["LONGITUD"], mode="markers",
                marker=dict(size=4, color=cat[1 % len(cat)], opacity=0.6),
                text=points["Registros"],
                hovertemplate="Registros en la ubicación: %{text}<extra></extra>",
                showlegend=False,
            ))

    layers = []
    if geo["dept_geo"] is not None:
        layers.append(dict(
            sourcetype="geojson", source=geo["dept_geo"], type="line",
            color=muted_text, line=dict(width=1.6), opacity=0.9,
        ))
    dept_labels = [(names["dep"][d].upper(), p) for d, p in geo["dept_points"].items() if d in names["dep"]]
    prov_labels = [(names["prov"][i], geo["prov_points"][i]) for i in ids if i in names["prov"] and i in geo["prov_points"]]
    layers.extend([
        label_layer(dept_labels, DEPT_LABEL_SIZE, text_color, maxzoom=LABEL_SWITCH_ZOOM),
        label_layer(prov_labels, PROV_LABEL_SIZE, muted_text, minzoom=LABEL_SWITCH_ZOOM),
    ])

    fig.update_layout(
        map=dict(
            style={
                "version": 8,
                "glyphs": "https://sharkusser.github.io/DataScienceENA2025_v2/fonts/{fontstack}/{range}.pbf",
                "sources": {},
                "layers": [{"id": "fondo", "type": "background", "paint": {"background-color": map_bg}}],
            },
            center=center, zoom=zoom, layers=layers,
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        dragmode="pan",
        uirevision=str(hash(tuple(ids))),
    )
    return fig


def monthly_harvest_chart(frame, selected_crops):
    months_present = frame["Mes_cosecha"].notna()
    if not months_present.any():
        return None

    harvest = frame.loc[months_present, ["Cultivo", "Mes_cosecha"]]
    ranking = harvest["Cultivo"].value_counts()
    crops = selected_crops or ranking[ranking > 0].head(3).index.tolist()
    harvest = harvest[harvest["Cultivo"].isin(crops)]
    counts = (
        harvest.assign(Mes_cosecha=harvest["Mes_cosecha"].astype(int))
        .groupby(["Mes_cosecha", "Cultivo"], observed=True).size()
        .unstack(fill_value=0)
        .reindex(index=range(1, 13), columns=crops, fill_value=0)
    )

    months = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
    fig = go.Figure()
    for crop in crops:
        fig.add_trace(go.Scatter(
            x=months, y=counts[crop], name=str(crop), mode="lines+markers",
            hovertemplate="%{x} · %{y:,d} registros<extra>%{fullData.name}</extra>",
        ))
    fig.update_layout(
        margin=dict(l=5, r=12, t=40, b=5),
        yaxis=dict(rangemode="tozero", title="Registros"),
        xaxis=dict(type="category"),
        legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom", title_text=""),
    )
    return fig


def province_bar_chart(frame, theme):
    top = (
        frame.groupby(["Departamento", "Provincia"], observed=True).size()
        .rename("Registros").reset_index()
        .nlargest(15, "Registros").sort_values("Registros")
    )
    if top.empty:
        return None

    top["Etiqueta"] = top["Provincia"].astype(str) + " (" + top["Departamento"].astype(str) + ")"
    fig = px.bar(
        top, x="Registros", y="Etiqueta", orientation="h", text="Registros",
        labels={"Registros": "Cantidad de registros", "Etiqueta": ""},
        color="Registros",
    )
    fig.update_traces(
        textposition="outside", cliponaxis=False,
        marker_line_color=theme.get("borderColor", "#E5DDCF"), marker_line_width=0.6,
    )
    fig.update_xaxes(range=[0, top["Registros"].max() * 1.15])
    fig.update_yaxes(automargin=True)
    fig.update_layout(margin=dict(l=5, r=35, t=10, b=5), coloraxis_showscale=False)
    return fig


def crop_treemap(frame, theme):
    share = frame["Cultivo"].value_counts()
    share = share[share > 0]
    if share.empty:
        return None

    top = share.head(15).rename_axis("Cultivo").reset_index(name="Registros")
    top["Cultivo"] = top["Cultivo"].astype(str)
    if len(share) > 15:
        top.loc[len(top)] = ["Otros", int(share.iloc[15:].sum())]

    fig = px.treemap(top, path=["Cultivo"], values="Registros", color="Registros")
    fig.update_traces(
        textinfo="label+percent root",
        marker=dict(line=dict(width=1.5, color=theme.get("backgroundColor", "#FBF9F4"))),
        hovertemplate="<b>%{label}</b><br>Registros: %{value:,}<br>Participación: %{percentRoot:.1%}<extra></extra>",
    )
    fig.update_layout(
        margin=dict(l=5, r=5, t=10, b=5),
        coloraxis_showscale=False,
        uniformtext=dict(minsize=10, mode="hide"),
    )
    return fig


def page_territory(frame, names, theme, geo_warning, show_points):
    prod_ids = frame["_prod"]
    producers = int(prod_ids[prod_ids >= 0].nunique()) if (prod_ids >= 0).any() else None
    n_crops = frame["P204_COD"].nunique() if "P204_COD" in frame.columns else frame["Cultivo"].nunique()

    kpis = [
        ("Registros de cultivo", f"{len(frame):,}"),
        ("Productores", f"{producers:,}" if producers is not None else "Sin datos"),
        ("Cultivos", f"{n_crops:,}"),
        ("Departamentos", f"{frame['Departamento'].nunique():,}"),
        ("Provincias", f"{frame['Provincia'].nunique():,}"),
    ]
    for col, (label, value) in zip(st.columns(len(kpis)), kpis):
        col.metric(label, value, border=True)

    if show_points:
        if geo_warning:
            st.caption(geo_warning)
        elif not (frame["LATITUD"].notna() & frame["LONGITUD"].notna()).any():
            st.caption("Sin coordenadas completas en esta selección.")

    left, right = st.columns([1.7, 1], gap="medium")
    with left.container(border=True):
        st.subheader("Mapa provincial")
        st.caption("Rueda del ratón para acercar · al acercarte aparecen las provincias")
        show(
            create_province_map(frame, names, theme, show_points),
            "map",
            "No hay información geográfica disponible para esta selección.",
            MAP_CONFIG,
        )
    with right.container(border=True):
        st.subheader("Registros por provincia · 10 principales")
        show(province_bar_chart(frame, theme), "province", "No hay provincias para comparar.")


def page_crops(frame, theme):
    left, right = st.columns(2, gap="medium")
    with left.container(border=True):
        st.subheader("Participación de los cultivos")
        show(crop_treemap(frame, theme), "tree", "No hay cultivos para mostrar.")
    with right.container(border=True):
        selected = st.session_state.get("filter_Cultivo", [])
        st.subheader(f"Inicio de cosecha por mes · {HARVEST_YEAR}")
        if not selected:
            st.caption("Hasta tres cultivos con más inicios de cosecha")
        show(
            monthly_harvest_chart(frame, selected),
            "trend",
            f"Sin inicios de cosecha en {HARVEST_YEAR} para esta selección.",
        )


def page_summary(frame):
    st.caption(
        "La equivalencia en kg corresponde a P219_EQUIV_KG. "
        "La suma de esta variable no debe interpretarse automáticamente como producción total."
    )
    c_group, c_sort, c_order, c_download = st.columns(
        [1.2, 1.2, 1, 1], gap="medium", vertical_alignment="bottom"
    )
    group_by = c_group.selectbox(
        "Agrupar resultados por", ["Cultivo", "Departamento", "Provincia"], key="table_group"
    )
    sort_by = c_sort.selectbox(
        "Ordenar tabla por",
        ["Registros", "Suma_kg", "Media_kg", "Mediana_kg", "Maximo_kg"],
        key="table_sort",
    )
    ascending = c_order.toggle("Orden ascendente", value=False, key="table_asc")

    aggregations = dict(
        Registros=("Cultivo", "size"),
        Cultivos_distintos=("Cultivo", "nunique"),
        Equivalencia_valida=("kg", "count"),
        Suma_kg=("kg", "sum"),
        Media_kg=("kg", "mean"),
        Mediana_kg=("kg", "median"),
        Minimo_kg=("kg", "min"),
        Maximo_kg=("kg", "max"),
        Desviacion_kg=("kg", "std"),
    )
    if group_by == "Cultivo":
        aggregations.pop("Cultivos_distintos")

    summary = (
        frame.groupby(group_by, dropna=False, observed=True)
        .agg(**aggregations).reset_index()
        .sort_values(sort_by, ascending=ascending, na_position="last")
        .round(2)
    )
    c_download.download_button(
        "⬇️ Descargar resumen en CSV",
        data=summary.to_csv(index=False).encode("utf-8-sig"),
        file_name="perfil_productivo_regional_ENA.csv",
        mime="text/csv",
        width="stretch",
    )
    st.dataframe(summary, width="stretch", hide_index=True, height=TABLE_H)


def page_records(frame):
    columns = [
        c for c in ["ANIO", "Departamento", "Provincia", "Cultivo", "P204_COD", "kg", "LATITUD", "LONGITUD"]
        if c in frame.columns
    ]
    view = frame[columns].head(MAX_TABLE_ROWS)
    if len(frame) > MAX_TABLE_ROWS:
        st.caption(
            f"Se muestran los primeros {MAX_TABLE_ROWS:,} de {len(frame):,} registros. "
            "Usa los filtros para acotar la consulta."
        )
    st.dataframe(view.rename(columns={"kg": "P219_EQUIV_KG"}), width="stretch", hide_index=True, height=TABLE_H)


def sidebar_filters(data):
    st.sidebar.title("Filtros")
    mask = np.ones(len(data), dtype=bool)

    years = sorted(data["ANIO"].dropna().unique().tolist())
    if len(years) > 1:
        selected = st.sidebar.multiselect("Año", years, default=[], placeholder="Todos", key="filter_year")
        if selected:
            mask &= data["ANIO"].isin(selected).to_numpy()

    for column in ("Departamento", "Provincia", "Cultivo"):
        options = sorted(data[column][mask].dropna().unique().tolist(), key=str)
        selected = st.sidebar.multiselect(column, options, default=[], placeholder="Todos", key=f"filter_{column}")
        if selected:
            mask &= data[column].isin(selected).to_numpy()

    search_text = st.sidebar.text_input(
        "Buscar cultivo o provincia", placeholder="Ej. papa, cacao, Huancayo..."
    ).strip()
    if search_text:
        crop_hits = data["Cultivo"].cat.categories[
            data["Cultivo"].cat.categories.str.contains(search_text, case=False, na=False, regex=False)
        ]
        prov_hits = data["Provincia"].cat.categories[
            data["Provincia"].cat.categories.str.contains(search_text, case=False, na=False, regex=False)
        ]
        mask &= (data["Cultivo"].isin(crop_hits) | data["Provincia"].isin(prov_hits)).to_numpy()

    show_points = st.sidebar.checkbox("Mostrar ubicaciones registradas", value=True)
    st.sidebar.divider()
    st.sidebar.caption(f"Registros después de los filtros: {int(mask.sum()):,}")
    return (data if mask.all() else data[mask]), show_points


PAGES = [
    "Distribución territorial",
    "Cultivos y evolución",
    "Resumen estadístico",
    "Registros filtrados",
]

try:
    data, geo_warning, names = load_data()
except Exception as error:
    st.error(f"No se pudieron cargar los datos: {error}")
    st.stop()

if data.empty:
    st.warning("El archivo Parquet no contiene registros.")
    st.stop()

theme = load_theme()

head, nav = st.columns([3.6, 1.2], gap="medium", vertical_alignment="center")
page = nav.selectbox("Tipo de análisis", PAGES, key="page", label_visibility="collapsed")
head.title(page)
head.caption("Perfil productivo regional · ENA 2025 · Muestra sin expansión")

filtered, show_points = sidebar_filters(data)
if filtered.empty:
    st.warning("No existen registros para los filtros seleccionados.")
    st.stop()

if page == PAGES[0]:
    page_territory(filtered, names, theme, geo_warning, show_points)
elif page == PAGES[1]:
    page_crops(filtered, theme)
elif page == PAGES[2]:
    page_summary(filtered)
else:
    page_records(filtered)
