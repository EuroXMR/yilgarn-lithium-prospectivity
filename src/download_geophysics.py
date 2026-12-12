"""Semana 3: recorte de las mallas geofísicas nacionales 2019 de Geoscience Australia
(CC BY 4.0, © Commonwealth of Australia) desde el servidor THREDDS de NCI (NetCDF Subset).

Se pide solo el área de estudio, con un paso (stride) que da unos 500 m, suficiente para
la malla de 1 km del proyecto. Nota: el stride toma muestras, no promedia; es una
simplificación documentada.
"""
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data/raw/geophysics"
BASE = ("https://thredds.nci.org.au/thredds/ncss/grid/iv65/"
        "Geoscience_Australia_Geophysics_Reference_Data_Collection/national_geophysical_compilations/")
BBOX = dict(west=119.0, east=122.6, south=-33.0, north=-30.5)
GRIDS = {  # nombre: (ruta, stride)
    "mag_tmi_rtp": ("Magmap2019/Magmap2019-grid-tmi_rtp-AWAGS_MAG_2019.nc", 6),
    "mag_tmi_rtp_1vd": ("Magmap2019/Magmap2019-grid-tmi_rtp_1vd-AWAGS_MAG_2019.nc", 6),
    "grav_cscba": ("Gravmap2019/Gravmap2019-grid-grv_cscba.nc", 1),
    "grav_cscba_1vd": ("Gravmap2019/Gravmap2019-grid-grv_cscba_1vd.nc", 1),
    "rad_k": ("Radmap2019/Radmap2019-grid-k_conc-Filtered-AWAGS_RAD_2019.nc", 5),
    "rad_th": ("Radmap2019/Radmap2019-grid-th_conc-Filtered-AWAGS_RAD_2019.nc", 5),
    "rad_u": ("Radmap2019/Radmap2019-grid-u_conc-Filtered-AWAGS_RAD_2019.nc", 5),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (path, stride) in GRIDS.items():
        q = dict(var="Band1", horizStride=stride, accept="netcdf4", **BBOX)
        url = BASE + path + "?" + urllib.parse.urlencode(q)
        dest = OUT / f"{name}.nc"
        with urllib.request.urlopen(url, timeout=600) as r:
            dest.write_bytes(r.read())
        print(f"{name}: {dest.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
