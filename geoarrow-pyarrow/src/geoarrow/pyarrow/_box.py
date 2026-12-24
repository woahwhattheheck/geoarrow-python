"""Polygon conversion for GeoArrow box bounds."""

from geoarrow.pyarrow import _type
from geoarrow.pyarrow._compute import as_geoarrow, as_wkb, push_all
from geoarrow.pyarrow._kernel import Kernel
from geoarrow.types import Dimensions, EdgeType

import pyarrow as pa
import pyarrow.compute as pc


def box_as_geometry(obj, obj_type, type=None):
    """Convert XY box bounds, splitting wrapped geographic longitudes at the seam."""
    # Casting a chunked extension array to its existing storage keeps its
    # Arrow buffers. Read the two columns without constructing Python wrapper
    # objects for every batch on the common, non-wrapped path.
    chunked = isinstance(obj, pa.ChunkedArray)
    has_reversed = False
    if obj_type.dimensions == Dimensions.XY:
        if chunked:
            boxes = obj.cast(obj_type.storage_type)
            xmin, xmax = pc.struct_field(boxes, 0), pc.struct_field(boxes, 2)
        else:
            boxes = obj.storage
            xmin, xmax = boxes.field(0), boxes.field(2)
        has_reversed = bool(pc.any(pc.greater(xmin, xmax)).as_py())

    chunks, masks = (), ()
    if has_reversed:
        chunks = obj.chunks if chunked else [obj]
        masks = []
        for chunk in chunks:
            xmin, ymin, xmax, ymax = chunk.storage.flatten()
            ranges = pc.and_(pc.greater(xmin, xmax), pc.less_equal(ymin, ymax))
            finite = pc.and_(pc.is_finite(xmin), pc.is_finite(xmax))
            wrapped = pc.fill_null(pc.and_(ranges, finite), False)
            masks.append(wrapped if pc.any(wrapped).as_py() else None)

    has_wrap = any(mask is not None for mask in masks)
    if type is None:
        type = _type.multipolygon() if has_wrap else _type.polygon()

    if not has_wrap:
        return Kernel.as_geoarrow(obj_type, type).push(obj)

    if obj_type.edge_type != EdgeType.PLANAR:
        raise ValueError("Wrapped boxes cannot be split exactly with non-planar edges")

    crs = obj_type.crs.to_json_dict() if obj_type.crs is not None else {}
    axes = crs.get("coordinate_system", {}).get("axis", ())

    def is_longitude(axis):
        unit = axis.get("unit")
        if isinstance(unit, dict):
            unit = unit.get("name")
        return axis.get("direction") == "east" and unit == "degree"

    if crs.get("type") != "GeographicCRS" or not any(map(is_longitude, axes)):
        raise ValueError("Wrapped boxes need a geographic longitude axis in degrees")

    def rectangle(w, s, e, n):
        return [[(w, s), (e, s), (e, n), (w, n), (w, s)]]

    wkb_type = _type.wkb().with_crs(obj_type.crs)
    multi_type = _type.multipolygon()
    converted = []
    for chunk, mask in zip(chunks, masks):
        wkb = push_all(Kernel.as_geoarrow, chunk, args={"type_out": wkb_type})
        if mask is not None:
            parts = []
            storage = chunk.storage.filter(mask)
            for w, s, e, n in zip(*(field.to_pylist() for field in storage.flatten())):
                if not (-180 <= e < w <= 180):
                    raise ValueError(
                        "Wrapped longitude bounds must be within [-180, 180]"
                    )
                if s == n or (w == 180 and e == -180):
                    raise ValueError("Degenerate wrapped boxes have no polygonal area")
                # The meridians +180 and -180 coincide; avoid a zero-area
                # polygon when exactly one of the two intervals ends there.
                pieces = []
                if w < 180:
                    pieces.append(rectangle(w, s, 180.0, n))
                if -180 < e:
                    pieces.append(rectangle(-180.0, s, e, n))
                parts.append(pieces)
            multi = multi_type.wrap_array(pa.array(parts, type=multi_type.storage_type))
            values = as_wkb(multi).storage
            wkb = wkb_type.wrap_array(pc.replace_with_mask(wkb.storage, mask, values))
        converted.append(wkb)

    if isinstance(obj, pa.ChunkedArray):
        intermediate = pa.chunked_array(converted, type=wkb_type)
    else:
        intermediate = converted[0]
    if (
        type.extension_name == wkb_type.extension_name
        and type.storage_type == wkb_type.storage_type
    ):
        return intermediate
    return as_geoarrow(intermediate, type)
