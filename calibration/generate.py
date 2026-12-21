"""Deterministic calibration set of rendered images, PDFs and ground truth.

No model downloads. All content is drawn using the bundled DejaVu Sans font.
"""

from __future__ import annotations

import html
import io
import json
import re
import shutil
import textwrap
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from PIL import Image, ImageDraw, ImageFont

CANVAS_W, CANVAS_H = 800, 1000
FONT_SIZE = 20
FONT_PATH = Path(__file__).resolve().parent / "fonts" / "DejaVuSans.ttf"
SOURCE_PDF_PATH = Path(__file__).resolve().parent / "form943.pdf"
SOURCE_GROUND_TRUTH_PATH = Path(__file__).resolve().parent / "form943.txt"

# Only decode complete references. html.unescape alone also consumes
# unterminated numbers and prefixes of unknown names in ordinary OCR text.
_ENTITY = re.compile(
    r"&(?:#(?:[xX][0-9A-Fa-f]{1,6}|[0-9]{1,7})|[A-Za-z][A-Za-z0-9]{1,31});"
)


def _decode_entity(match: re.Match[str]) -> str:
    ref = match.group()
    if ref.startswith("&#"):
        decoded = html.unescape(ref)
        return decoded if decoded and decoded != "\ufffd" else ref
    return html.entities.html5.get(ref[1:], ref)


def _font(size: int = FONT_SIZE) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if not FONT_PATH.is_file():
        raise ValueError(f"Bundled calibration font is missing: {FONT_PATH}")
    return ImageFont.truetype(str(FONT_PATH), size)


def normalize_text(text: str) -> str:
    """Normalize ground truth and OCR while retaining non-Latin scripts."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    # A reread may spell an apostrophe as &#x27;. Decode once after removing
    # markup so escaped text like &lt;123&gt; cannot be mistaken for a tag.
    if "&" in text:
        text = unicodedata.normalize("NFKC", _ENTITY.sub(_decode_entity, text))
    normalized = "".join(char.casefold() if char.isalnum() else " " for char in text)
    return " ".join(normalized.split())


@dataclass
class CalibrationItem:
    """Describe a named calibration fixture and its expected recognized text."""

    name: str
    kind: str
    path: str
    ground_truth: str
    gpu_only: bool = False


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _draw_text_page(lines: list[str]) -> bytes:
    img = Image.new("RGB", (CANVAS_W, CANVAS_H), "white")
    draw = ImageDraw.Draw(img)
    font = _font()
    y = 40
    for line in lines:
        draw.text((40, y), line, fill="black", font=font)
        y += FONT_SIZE + 8
    return _png_bytes(img)


def _draw_table_page() -> tuple[bytes, str]:
    img = Image.new("RGB", (CANVAS_W, CANVAS_H), "white")
    draw = ImageDraw.Draw(img)
    font = _font()
    headers = ["Name", "Value", "Unit"]
    rows = [
        ["Alpha", "100", "kg"],
        ["Beta", "250", "m"],
        ["Gamma", "3.14", "rad"],
    ]
    x_positions = [40, 300, 500]
    y = 40
    for col, header in enumerate(headers):
        draw.text((x_positions[col], y), header, fill="black", font=font)
    y += FONT_SIZE + 12
    draw.line([(30, y - 4), (700, y - 4)], fill="black", width=2)
    for row in rows:
        for col, val in enumerate(row):
            draw.text((x_positions[col], y), val, fill="black", font=font)
        y += FONT_SIZE + 10
    ground_truth = (
        "| Name | Value | Unit |\n|---|---|---|\n"
        "| Alpha | 100 | kg |\n| Beta | 250 | m |\n| Gamma | 3.14 | rad |"
    )
    return _png_bytes(img), ground_truth


def _draw_formula_page() -> tuple[bytes, str]:
    img = Image.new("RGB", (CANVAS_W, CANVAS_H), "white")
    draw = ImageDraw.Draw(img)
    font = _font(28)
    draw.text((100, 400), "E = mc^2", fill="black", font=font)
    draw.text((100, 450), "a^2 + b^2 = c^2", fill="black", font=font)
    return _png_bytes(img), "E = mc^2\na^2 + b^2 = c^2"


def _draw_dense_page() -> tuple[bytes, str]:
    img = Image.new("RGB", (CANVAS_W, CANVAS_H), "white")
    draw = ImageDraw.Draw(img)
    font = _font(14)
    left_lines = [f"Left column line {i}." for i in range(1, 25)]
    right_lines = [f"Right column line {i}." for i in range(1, 25)]
    y = 40
    for line in left_lines:
        draw.text((40, y), line, fill="black", font=font)
        y += 18
    y = 40
    for line in right_lines:
        draw.text((420, y), line, fill="black", font=font)
        y += 18
    gt = "\n".join(left_lines + right_lines)
    return _png_bytes(img), gt


def _make_multipage_pdf() -> bytes:
    """Render one text line per page and assemble a real multi-page PDF.

    Previously this created blank pages (no text was ever drawn), so the PDF
    rasterized to white and OCR returned nothing.
    """
    pages_text = ["Page one content.", "Page two content.", "Page three content."]
    font = _font()
    images: list[Image.Image] = []
    for text in pages_text:
        img = Image.new("RGB", (CANVAS_W, CANVAS_H), "white")
        # Draw in the page body (not the top margin) so layout classifies it as
        # body text; a top-of-page line is tagged "header" and dropped from the
        # document markdown.
        ImageDraw.Draw(img).text((40, CANVAS_H // 2), text, fill="black", font=font)
        images.append(img)
    buf = io.BytesIO()
    images[0].save(
        buf,
        format="PDF",
        save_all=True,
        append_images=images[1:],
        resolution=100.0,
        creationDate=time.gmtime(0),
        modDate=time.gmtime(0),
    )
    for image in images:
        image.close()
    return buf.getvalue()


# Original prose in reading order, independent of the model and evaluation PDFs.
FIELD_REPORT = (
    (
        "North shore",
        "The lake level fell by 12 cm after the sluice opened. Reeds now "
        "cover the lower bank and obscure the wooden marker. To read the "
        "gauge, follow the path behind the boathouse and look across the "
        "narrow inlet.",
    ),
    (
        "Upper valley",
        "Rain returned on Friday and filled the channels beside the road. The "
        "eastern path remains open. Visitors approaching from the village "
        "should leave their bicycles near the gate and cross the meadow on "
        "foot.",
    ),
    (
        "Forest trails",
        "Volunteers cleared fallen branches from the main trail. New signs "
        "mark both entrances to the reserve. The route through the pine grove "
        "will reopen once the ground dries enough to support the larger "
        "equipment.",
    ),
    (
        "Spring survey",
        "The team visited 18 sites during the first week of May. Two sites "
        "need another visit because rising water covered the small plants "
        "along the edge of the pond. The rest of the observations are ready "
        "for review.",
    ),
    (
        "Bird counts",
        "Herons returned to the marsh in early April. Most nests are near the "
        "old bridge. Observers used the platform on the opposite bank to "
        "count the adults without disturbing the birds as they returned with "
        "food.",
    ),
    (
        "River samples",
        "The water stayed clear all week. Staff took samples at noon from the "
        "same bend in the river and recorded the temperature in the shade. "
        "The laboratory will send the results directly to the regional "
        "office.",
    ),
    (
        "Stone crossing",
        "The footbridge is open again after crews replaced the western rail. "
        "A shallow pool has formed under the central arch. The next "
        "inspection will cover the stone steps on the far side and the "
        "approach from the road.",
    ),
    (
        "South pasture",
        "Wild flowers cover the slope above the stream. Grazing resumes in "
        "September after the last seeds have fallen. The farm manager has "
        "agreed to keep the smaller field open for the final survey of the "
        "summer.",
    ),
    (
        "Weather station",
        "The sensor recorded 24 mm of rain during the storm. The battery is "
        "fully charged and the signal has returned. Staff compared the "
        "automatic readings with the figures in the paper register before "
        "leaving the station.",
    ),
    (
        "Visitor centre",
        "The new map is on display beside the entrance. Guides are available "
        "at the desk each morning. Groups arriving by coach can use the side "
        "gate to reach the covered area where the afternoon walks begin.",
    ),
    (
        "Woodland plots",
        "Young oak trees survived the frost along the eastern edge of the "
        "wood. The next survey begins in May. Teams will measure the height "
        "of each tree and note any damage to the bark on the lower part of "
        "the trunk.",
    ),
    (
        "Coastal route",
        "The ferry runs twice a day when the tide allows a safe landing. Book "
        "a place before departure and check the notice at the harbour. The "
        "return walk follows the cliffs and ends at the small station near "
        "the beach.",
    ),
    (
        "Research notes",
        "Review the results by Friday and send corrections to the editor. "
        "Each entry should include the location and the name of the observer. "
        "Keep the original field sheets in the archive until the annual "
        "review is complete.",
    ),
    (
        "Next edition",
        "The autumn report follows in October. Field notes are due next month "
        "so the team can compare the summer results with the spring records. "
        "A short meeting at the library will give residents a chance to "
        "discuss the findings.",
    ),
)

OPERATIONS_BULLETIN = (
    (
        "Ordini ricevuti",
        "Il reparto ha registrato 48 ordini nella giornata di lunedì. Gran "
        "parte delle richieste riguarda i ricambi per i macchinari installati "
        "in primavera. Prima di assegnare una data di consegna, il personale "
        "verifica la disponibilità dei materiali nel deposito centrale.",
    ),
    (
        "Controllo dei materiali",
        "I tecnici hanno verificato i campioni prima della consegna. Per ogni "
        "lotto hanno confrontato le misure con i dati riportati sulla scheda "
        "del fornitore. I campioni di riferimento rimarranno in laboratorio "
        "fino alla conclusione delle prove di montaggio.",
    ),
    (
        "Deposito centrale",
        "I ricambi sono disponibili nella seconda corsia del magazzino. Il "
        "responsabile ha spostato le confezioni più pesanti sui ripiani "
        "inferiori e ha aggiornato la mappa delle posizioni. Le nuove "
        "etichette riportano il codice del prodotto e la data di arrivo.",
    ),
    (
        "Piano di produzione",
        "La linea di montaggio riprenderà il lavoro martedì mattina. Nel "
        "turno di apertura la squadra preparerà i componenti per le consegne "
        "locali. Il personale del turno successivo potrà consultare il "
        "programma aggiornato sul pannello vicino alla macchina principale.",
    ),
    (
        "Rapporto di collaudo",
        "Il laboratorio ha completato le prove su 32 componenti. I risultati "
        "sono disponibili nella cartella del progetto insieme alle fotografie "
        "dei campioni. La prossima verifica riguarda la tenuta delle "
        "guarnizioni dopo un ciclo completo di funzionamento continuo.",
    ),
    (
        "Gestione dei resi",
        "Ogni pacco deve riportare il codice della pratica di reso. Gli "
        "addetti controllano lo stato della confezione al momento del ritiro "
        "e registrano le eventuali anomalie. Una copia della ricevuta viene "
        "inviata al cliente appena la merce raggiunge il deposito.",
    ),
    (
        "Consegne locali",
        "Il primo giro di consegne parte dalla sede di Torino. Il percorso "
        "prevede una sosta presso la filiale di zona per ritirare i "
        "contenitori vuoti. Al rientro gli autisti consegneranno le ricevute "
        "al personale che segue i rapporti con i punti vendita.",
    ),
    (
        "Trasporto ferroviario",
        "La spedizione per Verona arriverà entro giovedì sera. Il vettore ha "
        "confermato la disponibilità di un mezzo per il trasferimento dalla "
        "stazione allo stabilimento. La squadra di ricevimento è stata "
        "informata della variazione rispetto al programma iniziale.",
    ),
    (
        "Servizio clienti",
        "Il nuovo sportello sarà aperto anche il venerdì pomeriggio. I "
        "clienti possono prenotare un appuntamento indicando il numero della "
        "pratica e il reparto interessato. Le richieste ricevute durante il "
        "fine settimana saranno esaminate alla riapertura degli uffici.",
    ),
    (
        "Prossima riunione",
        "I responsabili presenteranno i dati mensili alla direzione. La "
        "discussione riguarderà i tempi di consegna e le richieste di "
        "assistenza ricevute dalle filiali. Il verbale della riunione "
        "precedente è disponibile per la consultazione presso la segreteria "
        "del reparto.",
    ),
)


def _section_pdf(
    title: str, sections: tuple[tuple[str, str], ...], columns: int
) -> tuple[bytes, str]:
    """Render a letter page with separately recognizable headings and bodies."""
    rows = (len(sections) + columns - 1) // columns
    width = 1440 // columns
    heading = _font(32)
    body = _font(21 if columns == 2 else 23)
    lines = [title]
    with Image.new("RGB", (1600, 2200), "white") as page:
        draw = ImageDraw.Draw(page)
        draw.text((100, 110), title, font=_font(50), fill="black")
        for i, (label, text) in enumerate(sections):
            row, column = divmod(i, columns)
            if columns > 1:
                # Make the left-to-right reading order explicit on the page.
                label = f"{i + 1}. {label}"
            x = 100 + column * width
            y = 260 + row * (1840 // rows)
            draw.text((x, y), label, font=heading, fill="#223955")
            text = textwrap.fill(text, width=52 if columns == 2 else 100)
            origin = (x, y + 48)
            _, _, right, bottom = draw.multiline_textbbox(
                origin, text, font=body, spacing=5
            )
            if right > x + width - 40 or bottom > y + 1840 // rows - 16:
                raise ValueError(f"Calibration paragraph does not fit: {label}")
            draw.multiline_text(origin, text, font=body, fill="black", spacing=5)
            lines.extend((label, text))
        buf = io.BytesIO()
        page.save(
            buf,
            format="PDF",
            resolution=200,
            quality=92,
            creationDate=time.gmtime(0),
            modDate=time.gmtime(0),
        )
    return buf.getvalue(), "\n".join(lines)


def generate_calibration_set(output_dir: Path) -> list[CalibrationItem]:
    """Write deterministic image/PDF fixtures and their ground-truth manifest.

    Create the destination directory when absent and overwrite generated fixture
    files. Return the same ordered fixture metadata written to ground_truth.json.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    items: list[CalibrationItem] = []

    # plain_text.png
    text_lines = [
        "The quick brown fox",
        "jumps over the lazy dog.",
        "Lorem ipsum dolor sit amet.",
    ]
    (output_dir / "plain_text.png").write_bytes(_draw_text_page(text_lines))
    items.append(
        CalibrationItem("plain_text", "text", "plain_text.png", "\n".join(text_lines))
    )

    # simple_table.png
    tbl_bytes, tbl_gt = _draw_table_page()
    (output_dir / "simple_table.png").write_bytes(tbl_bytes)
    items.append(CalibrationItem("simple_table", "table", "simple_table.png", tbl_gt))

    # formula.png
    form_bytes, form_gt = _draw_formula_page()
    (output_dir / "formula.png").write_bytes(form_bytes)
    items.append(CalibrationItem("formula", "formula", "formula.png", form_gt))

    # dense_page.png
    dense_bytes, dense_gt = _draw_dense_page()
    (output_dir / "dense_page.png").write_bytes(dense_bytes)
    items.append(CalibrationItem("dense_page", "text", "dense_page.png", dense_gt))

    # multipage.pdf
    pdf_bytes = _make_multipage_pdf()
    (output_dir / "multipage.pdf").write_bytes(pdf_bytes)
    items.append(
        CalibrationItem(
            "multipage",
            "pdf",
            "multipage.pdf",
            "Page one content.\nPage two content.\nPage three content.",
        )
    )

    # Official IRS three-page form with dense fields, tables, and instructions.
    shutil.copyfile(SOURCE_PDF_PATH, output_dir / "form943.pdf")
    form943_ground_truth = SOURCE_GROUND_TRUTH_PATH.read_text(encoding="utf-8")
    items.append(
        CalibrationItem("irs_form_943", "pdf", "form943.pdf", form943_ground_truth)
    )

    for name, title, sections, columns in (
        ("field_report", "Regional field report", FIELD_REPORT, 2),
        ("operations_bulletin", "Bollettino operativo", OPERATIONS_BULLETIN, 1),
    ):
        data, text = _section_pdf(title, sections, columns)
        (output_dir / f"{name}.pdf").write_bytes(data)
        items.append(CalibrationItem(name, "pdf", f"{name}.pdf", text, gpu_only=True))

    gt_path = output_dir / "ground_truth.json"
    records = [asdict(item) for item in items]
    for record in records:
        if not record["gpu_only"]:
            del record["gpu_only"]
    gt_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return items


def load_ground_truth(path: Path) -> list[CalibrationItem]:
    """Load fixture metadata after validating names, kinds and confined paths.

    Raise ValueError for unreadable JSON, invalid records, duplicate names or
    paths that escape the calibration directory.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid calibration ground truth: {path}") from exc
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a nonempty list of fixtures")
    items = []
    names = set()
    for index, value in enumerate(data):
        context = f"{path}: fixture {index}"
        if not isinstance(value, dict):
            raise ValueError(f"{context}: expected an object")  # noqa: TRY004 - invalid JSON contract
        for field in ("name", "kind", "path", "ground_truth"):
            if not isinstance(value.get(field), str) or not value[field].strip():
                raise ValueError(f"{context}: {field} must be a nonempty string")
        if value["name"] in names:
            raise ValueError(f"{context}: duplicate name {value['name']}")
        if value["kind"] not in {"text", "table", "formula", "pdf"}:
            raise ValueError(f"{context}: unknown kind")
        gpu_only = value.get("gpu_only", False)
        if not isinstance(gpu_only, bool) or (gpu_only and value["kind"] != "pdf"):
            raise ValueError(f"{context}: gpu_only must be a boolean reserved for PDFs")
        relative = PurePosixPath(value["path"])
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or "\\" in value["path"]
            or ":" in value["path"]
        ):
            raise ValueError(f"{context}: path must be relative and inside calibration")
        resolved = (path.parent / relative).resolve()
        if not resolved.is_relative_to(path.parent.resolve()):
            raise ValueError(f"{context}: path escapes calibration")
        if not normalize_text(value["ground_truth"]):
            raise ValueError(f"{context}: ground_truth is empty after normalization")
        if not resolved.is_file():
            raise ValueError(f"{context}: missing fixture {value['path']}")
        names.add(value["name"])
        items.append(
            CalibrationItem(
                gpu_only=gpu_only,
                **{
                    field: value[field]
                    for field in ("name", "kind", "path", "ground_truth")
                },
            )
        )
    return items
