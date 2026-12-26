"""Boolean union via skia-pathops (OpBuilder) and strict contour validation."""

from __future__ import annotations

import math
from typing import Any

import pathops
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
) -> tuple[list[list[tuple[float, float]]], dict[str, Any]]:
    """Union stroke polygons via skia-pathops OpBuilder (non-zero winding) and validate geometry."""
    if not polygons:
        raise OutlineValidationError("No stroke polygons provided")

    try:
        from mogu._native import clean_simple_polygon_native as _clean_simple_poly_native
    except Exception:
        _clean_simple_poly_native = None

    builder = pathops.OpBuilder()
    added = 0
    r_clean = float(cleanup_radius) if cleanup_radius and cleanup_radius > 0 else 0.0

    def _iter_valid_polys(
        pts_in: list[tuple[float, float]],
    ) -> list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]]:
        if len(pts_in) < 3:
            return []
        if _clean_simple_poly_native is not None:
            fast = _clean_simple_poly_native(pts_in, cleanup_radius=r_clean, min_area=1.0, force_ccw=True)
            if fast is not None:
                m_cnt, ring = fast
                return [(ring, [])] if m_cnt >= 3 else []
        try:
            g = Polygon(pts_in)
            if not g.is_valid:
                g = g.buffer(0)
            if g.is_empty:
                return []
            polys = list(g.geoms) if isinstance(g, MultiPolygon) else ([g] if isinstance(g, Polygon) else [])
            out_polys: list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]] = []
            for pg in polys:
                if pg.is_empty or pg.area < 1.0:
                    continue
                # Morphological opening (erode then dilate by the same tiny radius) removes
                # hairline spurs / paper-fibre spikes attached to the stroke boundary while
                # preserving the overall stroke body and enclosed counters.
                if cleanup_radius and cleanup_radius > 0:
                    try:
                        cleaned = pg.buffer(-cleanup_radius, join_style=2).buffer(cleanup_radius, join_style=2)
                        if not cleaned.is_empty and cleaned.area >= max(1.0, pg.area * 0.55):
                            pg = cleaned if isinstance(cleaned, Polygon) else max(
                                (g for g in getattr(cleaned, "geoms", []) if isinstance(g, Polygon) and not g.is_empty),
                                key=lambda g: g.area,
                                default=pg,
                            )
                    except Exception:  # noqa: BLE001
                        pass
                # Orient exterior CCW (+1) and interior holes CW (-1) so WINDING fill preserves closed-loop counters
                pg = orient_polygon(pg, sign=1.0)
                ext = [(float(x), float(y)) for x, y in list(pg.exterior.coords)[:-1]]
                if len(ext) < 3:
                    continue
                holes: list[list[tuple[float, float]]] = []
                for interior in pg.interiors:
                    h_pts = [(float(x), float(y)) for x, y in list(interior.coords)[:-1]]
                    if len(h_pts) >= 3 and abs(_polygon_area(h_pts)) >= 1.0:
                        holes.append(h_pts)
                out_polys.append((ext, holes))
            return out_polys
        except Exception:  # noqa: BLE001
            return []

    valid_rings: list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]] = []
    for poly in polygons:
        for ext_ring, hole_rings in _iter_valid_polys(poly):
            valid_rings.append((ext_ring, hole_rings))
            sp = pathops.Path()
            sp.fillType = pathops.FillType.WINDING
            sp.moveTo(ext_ring[0][0], ext_ring[0][1])
            for x, y in ext_ring[1:]:
                sp.lineTo(x, y)
            sp.close()
            for hole in hole_rings:
                sp.moveTo(hole[0][0], hole[0][1])
                for x, y in hole[1:]:
                    sp.lineTo(x, y)
                sp.close()
            builder.add(sp, pathops.PathOp.UNION)
            added += 1

    if added == 0:
        raise OutlineValidationError("No valid stroke polygons (>= 3 points) provided")

    contours: list[list[tuple[float, float]]] = []
    try:
        # OpBuilder.resolve() already resolves and simplifies the unioned SkPath;
        # nesting orientation is enforced deterministically below.
        combined = builder.resolve()
    except Exception as exc:  # noqa: BLE001
        # Deterministic Shapely unary_union fallback when Skia pathops hits
        # collinear/nearly-tangent loops (e.g. dense seal-script strokes).
        try:
            from shapely.ops import unary_union
            sh_polys = []
            for ext_ring, hole_rings in valid_rings:
                pg = Polygon(ext_ring, hole_rings) if hole_rings else Polygon(ext_ring)
                if not pg.is_valid:
                    pg = pg.buffer(0)
                if not pg.is_empty:
                    sh_polys.append(pg)
            merged = unary_union(sh_polys)
            if merged.is_empty:
                raise OutlineValidationError(f"pathops union failed: {exc}") from exc
            geoms = list(merged.geoms) if isinstance(merged, MultiPolygon) else ([merged] if isinstance(merged, Polygon) else [])
            for pg in geoms:
                if pg.is_empty or pg.area < 1.0:
                    continue
                pg = orient_polygon(pg, sign=1.0)
                ext = [(round(float(x), 2), round(float(y), 2)) for x, y in list(pg.exterior.coords)[:-1]]
                if len(ext) >= 3 and abs(_polygon_area(ext)) > 1.0:
                    contours.append(_simplify_contour(ext, tol=simplify_tol))
                for interior in pg.interiors:
                    h_pts = [(round(float(x), 2), round(float(y), 2)) for x, y in list(interior.coords)[:-1]]
                    if len(h_pts) >= 3 and abs(_polygon_area(h_pts)) > 1.0:
                        contours.append(_simplify_contour(h_pts, tol=simplify_tol))
            combined = None
        except OutlineValidationError:
            raise
        except Exception:  # noqa: BLE001
            raise OutlineValidationError(f"pathops union failed: {exc}") from exc

    for sub in (combined.contours if combined is not None else ()):
        pts: list[tuple[float, float]] = []
        for verb, coords in sub:
            if verb == pathops.PathVerb.MOVE:
                pts.append((float(coords[0][0]), float(coords[0][1])))
            elif verb == pathops.PathVerb.LINE:
                pts.append((float(coords[0][0]), float(coords[0][1])))
            elif verb == pathops.PathVerb.QUAD and pts:
                p0 = pts[-1]
                p1 = (float(coords[0][0]), float(coords[0][1]))
                p2 = (float(coords[1][0]), float(coords[1][1]))
                for step in range(1, 5):
                    t = step / 4.0
                    u = 1.0 - t
                    pts.append((u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0],
                                u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]))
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
        if len(dedup) >= 3 and abs(_polygon_area(dedup)) > 1.0:
            contours.append(_simplify_contour(dedup, tol=simplify_tol))

    if not contours:
        raise OutlineValidationError("Boolean union produced zero non-degenerate contours")

    upm_val = max(1.0, float(upm))
    # Remove tiny noise islands/specks and enforce a consistent nesting orientation:
    # even-depth rings (outer boundaries) are CCW (+), odd-depth rings (counters) are CW (-).
    ring_min = float(min_ring_area) if min_ring_area and min_ring_area > 0 else upm_val * upm_val * 0.00003
    if len(contours) == 1:
        c0 = contours[0]
        a0 = _polygon_area(c0)
        if abs(a0) < ring_min:
            raise OutlineValidationError("All union contours were below minimum ring area")
        contours = [list(reversed(c0)) if a0 < 0 else c0]
    else:
        filtered = [c for c in contours if abs(_polygon_area(c)) >= ring_min]
        if not filtered:
            raise OutlineValidationError("All union contours were below minimum ring area")
        nat_depths = None
        all_verified_simple = False
        if _clean_simple_poly_native is not None:
            try:
                from mogu._native import contour_nesting_depths_native
                # Use C99 ray-casting nesting depths when every contour is strictly simple
                all_simple = all(
                    (chk := _clean_simple_poly_native(c, cleanup_radius=0.0, min_area=ring_min, force_ccw=False)) is not None
                    and chk[0] >= 3
                    for c in filtered
                )
                if all_simple:
                    all_verified_simple = True
                    nat_depths = contour_nesting_depths_native(filtered)
            except Exception:  # noqa: BLE001
                nat_depths = None
        if nat_depths is not None and len(nat_depths) == len(filtered):
            normalised: list[list[tuple[float, float]]] = []
            for ring, depth in zip(filtered, nat_depths):
                want_positive = (depth % 2 == 0)
                area = _polygon_area(ring)
                if (area >= 0) != want_positive:
                    ring = list(reversed(ring))
                normalised.append(ring)
            contours = normalised
        else:
            kept: list[tuple[list[tuple[float, float]], Polygon]] = []
            for c in filtered:
                try:
                    pg = Polygon(c)
                    if pg.is_empty or pg.area < ring_min:
                        continue
                    kept.append((c, pg))
                except Exception:  # noqa: BLE001
                    continue
            if not kept:
                raise OutlineValidationError("All union contours were below minimum ring area")
            normalised = []
            for i, (ring, pg) in enumerate(kept):
                try:
                    probe = pg.representative_point()
                except Exception:  # noqa: BLE001
                    probe = None
                depth = 0
                if probe is not None:
                    for j, (_other_ring, other_pg) in enumerate(kept):
                        if i == j:
                            continue
                        try:
                            if other_pg.contains(probe):
                                depth += 1
                        except Exception:  # noqa: BLE001
                            continue
                want_positive = (depth % 2 == 0)
                area = _polygon_area(ring)
                if (area >= 0) != want_positive:
                    ring = list(reversed(ring))
                normalised.append(ring)
            contours = normalised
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

    if len(contours) > 1 and locals().get("all_verified_simple", False):
        validated_contours = contours
    else:
        validated_contours = []
    for idx, contour in ([] if (len(contours) > 1 and locals().get("all_verified_simple", False)) else enumerate(contours)):
        if _clean_simple_poly_native is not None:
            chk = _clean_simple_poly_native(contour, cleanup_radius=0.0, min_area=1.0, force_ccw=False)
            if chk is not None and chk[0] >= 3:
                validated_contours.append(contour)
                continue
        poly = Polygon(contour)
        if not poly.is_valid:
            repaired = poly.buffer(0)
            orig_sign = 1.0 if _polygon_area(contour) >= 0 else -1.0
            rep_polys = (
                list(repaired.geoms)
                if isinstance(repaired, MultiPolygon)
                else ([repaired] if isinstance(repaired, Polygon) else [])
            )
            valid_added = False
            for rp in rep_polys:
                if rp.is_empty or rp.area < 1.0 or not rp.is_valid:
                    continue
                coords = [(round(float(x), 2), round(float(y), 2)) for x, y in list(rp.exterior.coords)[:-1]]
                if len(coords) < 3:
                    continue
                if (_polygon_area(coords) >= 0) != (orig_sign >= 0):
                    coords.reverse()
                validated_contours.append(coords)
                valid_added = True
                for interior in rp.interiors:
                    h_coords = [(round(float(x), 2), round(float(y), 2)) for x, y in list(interior.coords)[:-1]]
                    if len(h_coords) < 3 or abs(_polygon_area(h_coords)) < 1.0:
                        continue
                    if (_polygon_area(h_coords) >= 0) == (orig_sign >= 0):
                        h_coords.reverse()
                    validated_contours.append(h_coords)
            if not valid_added:
                raise OutlineValidationError(f"Contour {idx} failed Shapely validity / self-intersection check")
        else:
            validated_contours.append(contour)
    contours = validated_contours

    final_areas = [_polygon_area(c) for c in contours]
    stats = {
        "contour_count": len(contours),
        "hole_count": sum(1 for a in final_areas if a < 0),
        "area_ratio": round(area_ratio, 5),
        "point_count": sum(len(c) for c in contours),
    }
    return contours, stats
