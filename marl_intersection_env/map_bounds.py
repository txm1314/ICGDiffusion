import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

try:
    import pyproj
except ImportError:  # pragma: no cover - depends on local environment
    pyproj = None


@dataclass(frozen=True)
class MapBounds:
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    margin: float = 8.0

    def contains(self, x: float, y: float) -> bool:
        return (
            self.min_x - self.margin <= x <= self.max_x + self.margin
            and self.min_y - self.margin <= y <= self.max_y + self.margin
        )


class LL2XYProjector:
    def __init__(self, lat_origin: float = 0.0, lon_origin: float = 0.0):
        if pyproj is None:
            raise RuntimeError("pyproj is required for .osm map projection; use .osm_xy maps instead")
        zone = math.floor((lon_origin + 180.0) / 6.0) + 1
        self.projector = pyproj.Proj(proj="utm", ellps="WGS84", zone=zone, datum="WGS84")
        self.x_origin, self.y_origin = self.projector(lon_origin, lat_origin)

    def latlon2xy(self, lat: float, lon: float) -> Tuple[float, float]:
        x, y = self.projector(lon, lat)
        return x - self.x_origin, y - self.y_origin


def _way_type(way) -> Optional[str]:
    for tag in way.findall("tag"):
        if tag.get("k") == "type":
            return tag.get("v")
    return None


def load_map_bounds(map_file: str, lat_origin: float = 0.0, lon_origin: float = 0.0, margin: float = 8.0) -> MapBounds:
    root = ET.parse(map_file).getroot()
    points = {}
    for node in root.findall("node"):
        if node.get("x") is not None and node.get("y") is not None:
            points[int(node.get("id"))] = (float(node.get("x")), float(node.get("y")))
        else:
            projector = LL2XYProjector(lat_origin, lon_origin)
            points[int(node.get("id"))] = projector.latlon2xy(float(node.get("lat")), float(node.get("lon")))

    relevant_types = {
        "curbstone",
        "road_border",
        "line_thin",
        "line_thick",
        "stop_line",
        "pedestrian_marking",
        "bike_marking",
        "virtual",
    }
    xs, ys = [], []
    for way in root.findall("way"):
        if _way_type(way) not in relevant_types:
            continue
        for nd in way.findall("nd"):
            point = points.get(int(nd.get("ref")))
            if point is not None:
                xs.append(point[0])
                ys.append(point[1])

    if not xs or not ys:
        for x, y in points.values():
            xs.append(x)
            ys.append(y)
    return MapBounds(min(xs), min(ys), max(xs), max(ys), margin=margin)


def infer_map_file(track_file: str, maps_dir: str = "maps") -> Optional[str]:
    scenario = Path(track_file).parent.name
    xy_candidate = Path(maps_dir) / f"{scenario}.osm_xy"
    if xy_candidate.exists():
        return str(xy_candidate)
    osm_candidate = Path(maps_dir) / f"{scenario}.osm"
    return str(osm_candidate) if osm_candidate.exists() else None
