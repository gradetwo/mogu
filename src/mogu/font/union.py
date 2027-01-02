"""Boolean union via vectorized GEOS (Shapely 2.x) with skia-pathops fallback and strict contour validation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pathops
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient as orient_polygon


class OutlineValidationError(ValueError):
    """Raised when a glyph outline fails boolean union or geometric sanity checks."""


def _polygon_area(contour: list[tuple[float, float]]) -> float:
    n = len(contour)
    if n < 3:
        return 0.0
    x0, y0 = contour[-1]
    area = 0.0
    for x1, y1 in contour:
        area += x0 * y1 - x1 * y0
        x0, y0 = x1, y1
    return 0.5 * area


def _simplify_contour(pts: list[tuple[float, float]], tol: float = 0.4) -> list[tuple[float, float]]:
    if len(pts) < 4:
        return pts
    try:
        from mogu._native import simplify_closed_contour_native
        nat = simplify_closed_contour_native(pts, tol=tol)
        if nat is not None and len(nat) >= 3:
            return nat
    except Exception:  # noqa: BLE001
        pass
    try:
        poly = Polygon(pts)
        if poly.is_empty:
            return pts
        simp = poly.simplify(tol, preserve_topology=True)
        if isinstance(simp, Polygon) and not simp.is_empty:
            coords = list(simp.exterior.coords)[:-1]
            if len(coords) >= 3:
                return [(round(float(x), 2), round(float(y), 2)) for x, y in coords]
    except Exception:  # noqa: BLE001
        pass
    return pts


def _extract_polygon_geoms(geom: Any) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty]
    geoms_attr = getattr(geom, "geoms", None)
    if geoms_attr is not None:
        out: list[Polygon] = []
        for g in geoms_attr:
            out.extend(_extract_polygon_geoms(g))
        return out
    return []


def _extract_coords_rounded(ring: Any) -> list[tuple[float, float]]:
    coords = shapely.get_coordinates(ring)
    n = len(coords)
    if n < 4:
        return []
    # Drop closing duplicate vertex; round to 0.01 UPM and drop consecutive duplicates.
    xs = np.round(coords[:-1, 0], 2).tolist()
    ys = np.round(coords[:-1, 1], 2).tolist()
    out: list[tuple[float, float]] = []
    last_x = None
    last_y = None
    for x, y in zip(xs, ys):
        if x != last_x or y != last_y:
            out.append((x, y))
            last_x = x
            last_y = y
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def _union_via_shapely(
    polygons: list[list[tuple[float, float]]],
    *,
    cleanup_radius: float,
    simplify_tol: float,
    ring_min: float,
    min_island_area: float = 0.0,
    hole_min: float = 240.0,
    pinhole_min_w: float = 4.5,
    sliver_outer_min_w: float = 3.0,
) -> list[list[tuple[float, float]]]:
    """Vectorized GEOS C++ boolean union + morphological opening + topology-preserving simplify."""
    raw_polys: list[Any] = []
    for pts in polygons:
        if len(pts) < 3:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] < 3:
            continue
        if not np.all(np.isfinite(arr[:, :2])):
            raise OutlineValidationError("Non-finite coordinate in stroke polygon")
        raw_polys.append(shapely.polygons(arr[:, :2]))

    if not raw_polys:
        raise OutlineValidationError("No valid stroke polygons (>= 3 points) provided")

    geom_arr = np.array(raw_polys, dtype=object)
    valid_mask = shapely.is_valid(geom_arr)
    if not np.all(valid_mask):
        geom_arr[~valid_mask] = shapely.buffer(geom_arr[~valid_mask], 0.0)

    areas = shapely.area(geom_arr)
    keep_mask = (~shapely.is_empty(geom_arr)) & (areas >= 1.0)
    if not np.any(keep_mask):
        raise OutlineValidationError("No valid stroke polygons (>= 3 points) provided")

    merged = shapely.union_all(geom_arr[keep_mask])
    geoms = _extract_polygon_geoms(merged)
    if not geoms:
        raise OutlineValidationError("Boolean union produced zero non-degenerate contours")
    # Drop tiny disconnected islands (paper-grain specks / stray ink dots) when the
    # glyph has a real main body; keep every component if the whole glyph is a single
    # dot/short stroke.
    if min_island_area > 0.0 and len(geoms) > 1:
        kept_geoms = [pg for pg in geoms if pg.area >= float(min_island_area)]
        if kept_geoms:
            geoms = kept_geoms

    # Apply morphological opening (erode then dilate) per merged component to strip
    # hairline spurs / paper-fibre spikes while preserving thin valid strokes.
    opened_geoms: list[Polygon] = []
    if cleanup_radius > 0.0:
        for pg in geoms:
            if pg.area < 1.0:
                continue
            try:
                cleaned = shapely.buffer(
                    shapely.buffer(pg, -cleanup_radius, join_style="bevel"),
                    cleanup_radius,
                    join_style="bevel",
                )
                if not cleaned.is_empty and cleaned.area >= max(1.0, pg.area * 0.55):
                    opened_geoms.extend(_extract_polygon_geoms(cleaned))
                    continue
            except Exception:  # noqa: BLE001
                pass
            opened_geoms.append(pg)
    else:
        opened_geoms = [pg for pg in geoms if pg.area >= 1.0]

    if not opened_geoms:
        raise OutlineValidationError("Boolean union produced zero non-degenerate contours")
    max_opened_area = max((float(g.area) for g in opened_geoms), default=0.0)

    contours: list[list[tuple[float, float]]] = []
    tol = float(simplify_tol) if simplify_tol and simplify_tol > 0.0 else 0.0
    for pg in opened_geoms:
        if pg.area < ring_min:
            continue
        if tol > 0.0:
            try:
                simp = shapely.simplify(pg, tol, preserve_topology=True)
                simp_geoms = _extract_polygon_geoms(simp)
                if simp_geoms:
                    pg_list = simp_geoms
                else:
                    pg_list = [pg]
            except Exception:  # noqa: BLE001
                pg_list = [pg]
        else:
            pg_list = [pg]

        for spg in pg_list:
            if spg.area < ring_min:
                continue
            # GEOS MultiPolygon guarantees disjoint/properly nested components;
            # orient_polygon(sign=1.0) sets exterior CCW (+) and interiors CW (-).
            spg = orient_polygon(spg, sign=1.0)
            ext = _extract_coords_rounded(spg.exterior)
            ext_a = abs(_polygon_area(ext))
            if len(ext) < 3 or ext_a < ring_min:
                continue
            ext_perim = sum(
                math.hypot(ext[(k + 1) % len(ext)][0] - ext[k][0], ext[(k + 1) % len(ext)][1] - ext[k][1])
                for k in range(len(ext))
            )
            ext_eff_w = (2.0 * ext_a / ext_perim) if ext_perim > 1e-6 else 0.0
            if max_opened_area >= 4.0 * ext_a and (ext_a < min_island_area or ext_eff_w < sliver_outer_min_w):
                continue
            if _polygon_area(ext) < 0.0:
                ext.reverse()
            contours.append(ext)
            for interior in spg.interiors:
                h_pts = _extract_coords_rounded(interior)
                if len(h_pts) < 3:
                    continue
                ha = _polygon_area(h_pts)
                ha_abs = abs(ha)
                if ha_abs < hole_min:
                    continue
                h_perim = sum(
                    math.hypot(h_pts[(k + 1) % len(h_pts)][0] - h_pts[k][0], h_pts[(k + 1) % len(h_pts)][1] - h_pts[k][1])
                    for k in range(len(h_pts))
                )
                h_eff_w = (2.0 * ha_abs / h_perim) if h_perim > 1e-6 else 0.0
                if h_eff_w < pinhole_min_w:
                    continue
                if ha > 0.0:
                    h_pts.reverse()
                contours.append(h_pts)

    if not contours:
        raise OutlineValidationError("All union contours were below minimum ring area")
    return contours


def _union_via_pathops(
    polygons: list[list[tuple[float, float]]],
    *,
    simplify_tol: float,
    ring_min: float,
) -> list[list[tuple[float, float]]]:
    """Fallback boolean union via Skia pathops OpBuilder."""
    builder = pathops.OpBuilder()
    added = 0
    for pts in polygons:
        if len(pts) < 3:
            continue
        sp = pathops.Path()
        sp.fillType = pathops.FillType.WINDING
        sp.moveTo(float(pts[0][0]), float(pts[0][1]))
        for x, y in pts[1:]:
            sp.lineTo(float(x), float(y))
        sp.close()
        builder.add(sp, pathops.PathOp.UNION)
        added += 1
    if added == 0:
        raise OutlineValidationError("No valid stroke polygons (>= 3 points) provided")

    try:
        combined = builder.resolve()
    except Exception as exc:  # noqa: BLE001
        raise OutlineValidationError(f"pathops union failed: {exc}") from exc

    contours: list[list[tuple[float, float]]] = []
    for sub in combined.contours:
        pts: list[tuple[float, float]] = []
        for verb, coords in sub:
            if verb in (pathops.PathVerb.MOVE, pathops.PathVerb.LINE):
                pts.append((float(coords[0][0]), float(coords[0][1])))
            elif verb == pathops.PathVerb.QUAD and pts:
                p0 = pts[-1]
                p1 = (float(coords[0][0]), float(coords[0][1]))
                p2 = (float(coords[1][0]), float(coords[1][1]))
                for step in range(1, 5):
                    t = step / 4.0
                    u = 1.0 - t
                    pts.append((
                        u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0],
                        u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1],
                    ))
            elif verb == pathops.PathVerb.CUBIC and pts:
                p0 = pts[-1]
                p1 = (float(coords[0][0]), float(coords[0][1]))
                p2 = (float(coords[1][0]), float(coords[1][1]))
                p3 = (float(coords[2][0]), float(coords[2][1]))
                for step in range(1, 7):
                    t = step / 6.0
                    u = 1.0 - t
                    pts.append((
                        u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0],
                        u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1],
                    ))
            elif verb in (pathops.PathVerb.QUAD, pathops.PathVerb.CUBIC):
                pts.append((float(coords[-1][0]), float(coords[-1][1])))
        dedup: list[tuple[float, float]] = []
        last_x = 0.0
        last_y = 0.0
        for px, py in pts:
            if not dedup or (px - last_x) * (px - last_x) + (py - last_y) * (py - last_y) > 0.0225:
                rx = round(px, 2)
                ry = round(py, 2)
                dedup.append((rx, ry))
                last_x = rx
                last_y = ry
        if len(dedup) >= 3 and all(math.isfinite(px) and math.isfinite(py) for px, py in dedup) and abs(_polygon_area(dedup)) >= ring_min:
            contours.append(_simplify_contour(dedup, tol=simplify_tol))
    if not contours:
        raise OutlineValidationError("Boolean union produced zero non-degenerate contours")
    return contours


def union_and_validate_polygons(
    polygons: list[list[tuple[float, float]]],
    *,
    min_area_ratio: float = 0.01,
    max_area_ratio: float = 0.95,
    margin_em: float = 250.0,
    simplify_tol: float = 0.4,
    upm: float = 1000.0,
    cleanup_radius: float = 0.6,
    min_ring_area: float = 0.0,
    min_island_area: float | None = None,
) -> tuple[list[list[tuple[float, float]]], dict[str, Any]]:
    """Union stroke polygons via vectorized GEOS (Shapely 2.x) and validate geometry."""
    if not polygons:
        raise OutlineValidationError("No stroke polygons provided")

    upm_val = max(1.0, float(upm))
    r_clean = float(cleanup_radius) if cleanup_radius and cleanup_radius > 0 else 0.0
    ring_min = float(min_ring_area) if min_ring_area and min_ring_area > 0 else upm_val * upm_val * 0.00003
    island_min = (
        float(min_island_area)
        if min_island_area is not None and min_island_area >= 0
        else upm_val * upm_val * 0.00022
    )
    hole_min = max(ring_min, upm_val * upm_val * 0.00024)
    upm_scale = upm_val / 1000.0

    try:
        contours = _union_via_shapely(
            polygons,
            cleanup_radius=r_clean,
            simplify_tol=simplify_tol,
            ring_min=ring_min,
            min_island_area=island_min,
            hole_min=hole_min,
            pinhole_min_w=4.5 * upm_scale,
            sliver_outer_min_w=3.0 * upm_scale,
        )
    except OutlineValidationError:
        raise
    except Exception:  # noqa: BLE001
        contours = _union_via_pathops(
            polygons,
            simplify_tol=simplify_tol,
            ring_min=ring_min,
        )

    lo, hi = -margin_em, upm_val + margin_em
    for contour in contours:
        for x, y in contour:
            if not (math.isfinite(x) and math.isfinite(y)):
                raise OutlineValidationError("Non-finite coordinate in unioned outline")
            if x < lo or x > hi or y < lo or y > hi:
                raise OutlineValidationError(f"Outline coordinate out of bounds [{lo}, {hi}]: ({x}, {y})")

    signed_areas = [_polygon_area(c) for c in contours]
    net_area = abs(sum(signed_areas))
    area_ratio = net_area / (upm_val * upm_val)
    if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
        raise OutlineValidationError(
            f"Glyph ink area ratio {area_ratio:.4f} outside allowed [{min_area_ratio}, {max_area_ratio}]"
        )

    stats = {
        "contour_count": len(contours),
        "hole_count": sum(1 for a in signed_areas if a < 0),
        "area_ratio": round(area_ratio, 5),
        "point_count": sum(len(c) for c in contours),
    }
    return contours, stats
