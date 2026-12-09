"""Every layout label SDM gives a meaning to exists in PP-DocLayoutV4.

PP-DocLayoutV4 (PaddleOCR-VL 1.8) publishes the same 25-class label_list as
PP-DocLayoutV3 in its inference.yml. Quality checks, structure, relations and
json_rag classify blocks by these names; a renamed class would silently turn
a title into body text, so the names SDM relies on are pinned here.
"""

from ocrserver import json_rag, quality
from ocrserver.chunking import relations, structure

# label_list of PaddlePaddle/PP-DocLayoutV4 inference.yml, as published.
V4_LABELS = frozenset(
    {
        "abstract",
        "algorithm",
        "aside_text",
        "chart",
        "content",
        "display_formula",
        "doc_title",
        "figure_title",
        "footer",
        "footer_image",
        "footnote",
        "formula_number",
        "header",
        "header_image",
        "image",
        "inline_formula",
        "number",
        "paragraph_title",
        "reference",
        "reference_content",
        "seal",
        "table",
        "text",
        "vertical_text",
        "vision_footnote",
    }
)


def test_every_label_sdm_names_exists_in_pp_doclayoutv4():
    named = (
        set(quality.MARGINAL_LABELS)
        | set(quality.SUSPECT_LABELS)
        | structure.MARGINAL
        | structure.ASSETS
        | structure.HEADINGS
        | structure.TYPED
        | relations._CAPTIONS
        | relations._OBJECTS
        | relations._PROSE
        | set(json_rag.EXCLUDED)
        | set(json_rag._PAGE_FIELDS)
    )
    assert named - V4_LABELS == set()
