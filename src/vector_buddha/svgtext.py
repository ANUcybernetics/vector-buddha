"""Extract the SVG document from raw model output and describe it."""

import re
from xml.etree import ElementTree

_SVG = re.compile(r"<svg\b.*?</svg>", re.DOTALL)

DRAWABLE = frozenset(
    {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text"}
)


def extract_svg(raw: str) -> str | None:
    """Return the first complete, well-formed `<svg>` document in `raw`, or None.

    None means the model stopped before closing the document (usually the token
    limit) or wrote malformed XML.
    """
    match = _SVG.search(raw)
    if match is None:
        return None
    svg = match.group()
    try:
        ElementTree.fromstring(svg)
    except ElementTree.ParseError:
        return None
    return svg


def count_elements(svg: str) -> int:
    """Count the drawable elements (paths, shapes, text) in an SVG document."""
    root = ElementTree.fromstring(svg)
    return sum(1 for el in root.iter() if el.tag.rsplit("}", 1)[-1] in DRAWABLE)
