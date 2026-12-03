from vector_buddha.svgtext import count_elements, extract_svg

DOC = '<svg xmlns="http://www.w3.org/2000/svg"><g><path d="M0 0"/><rect/></g><text>hi</text></svg>'


def test_extracts_document_from_surrounding_text() -> None:
    assert extract_svg(f"Here you go:\n{DOC}\ntrailing") == DOC


def test_truncated_or_malformed_output_is_none() -> None:
    assert extract_svg(DOC[:-10]) is None
    assert extract_svg("<svg><rect></svg>") is None


def test_counts_drawable_elements_only() -> None:
    assert count_elements(DOC) == 3
