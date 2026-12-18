"""Prepare and validate the local review of CPU development references."""

import argparse
import csv
import io
import json
import os
from datetime import date
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote

FIELDS = ["id", "status", "reviewer", "date", "note", "correction", "correction_sha256"]
ERRORS = (OSError, ValueError, KeyError, TypeError, csv.Error, RuntimeError)


def _digest(data):
    return sha256(data).hexdigest()


def _local(root, name):
    """Reject alternate spellings and links that escape the input directory."""
    path = Path(name)
    if (
        path.anchor
        or not path.parts
        or path.as_posix() != name
        or ":" in name
        or "\\" in name
        or ".." in path.parts
    ):
        raise ValueError
    target = (root / path).resolve(strict=True)
    if target != root / path or not target.is_file():
        raise ValueError
    return target


def _records(protocol, corpus):
    split = json.loads(_local(corpus, "split.json").read_bytes())
    dev = set(split["dev"])
    reserved = {Path(p) for p in split["holdout"]}
    reserved |= {p.with_suffix(".truth.json") for p in reserved}
    seen = set()
    for group, size in (("pairs", 30), ("pages", 14)):
        if len(protocol[group]) != size:
            raise ValueError
        for row in protocol[group]:
            name = row["file"]
            if not isinstance(name, str):
                raise ValueError
            if group == "pairs":
                if not name.startswith("crops/"):
                    raise ValueError
                truth = Path(name).with_suffix(".truth.json").as_posix()
                image_hash, truth_hash = row["input"], row["truth"]
            else:
                if name not in dev:
                    raise ValueError
                truth = row["truth"]
                image_hash, truth_hash = row["sha256"], row["truth_sha256"]
            if Path(name) in reserved or Path(truth) in reserved:
                raise ValueError
            path = _local(corpus, name)
            ref = _local(corpus, truth)
            if (
                path in seen
                or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".pdf"}
                or ref.suffix != ".json"
                or _digest(path.read_bytes()) != image_hash
                or _digest(ref.read_bytes()) != truth_hash
            ):
                raise ValueError
            seen.add(path)
            item = dict(
                file=name, sha256=image_hash, truth=truth, truth_sha256=truth_hash
            )
            item["id"] = _digest(json.dumps(item, sort_keys=True).encode())
            yield item


def _read_csv(data, records):
    reader = csv.DictReader(
        io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True
    )
    if reader.fieldnames != FIELDS:
        raise ValueError
    rows = {}
    for row in reader:
        if None in row or None in row.values() or row["id"] in rows:
            raise ValueError
        rows[row["id"]] = row
    if rows.keys() != {r["id"] for r in records}:
        raise ValueError
    return rows


def _signed(row, output, original):
    source = json.loads(original)
    if (
        not isinstance(source, dict)
        or not row["reviewer"].strip()
        or date.fromisoformat(row["date"]).isoformat() != row["date"]
    ):
        return False
    if row["status"] == "approved":
        return not row["correction"] and not row["correction_sha256"]
    path = Path(row["correction"])
    if (
        row["status"] != "corrected"
        or path.parent != Path("corrections")
        or path.suffix != ".json"
        or path.as_posix() != row["correction"]
    ):
        return False
    root = output / "corrections"
    if root.resolve() != root:
        return False
    data = _local(root, path.name).read_bytes()
    if _digest(data) != row["correction_sha256"] or _digest(data) == _digest(original):
        return False
    updated = json.loads(data)
    return (
        isinstance(updated, dict)
        and source.keys() <= updated.keys()
        and updated.get("source") == source.get("source")
        and all(
            isinstance(updated[key], type(value))
            for key, value in source.items()
            if value is not None
        )
    )


def _evaluate(protocol, corpus, output):
    raw = protocol.read_bytes()
    records = list(_records(json.loads(raw), corpus))
    judgments = _local(output, "giudizi.csv").read_bytes()
    rows = _read_csv(judgments, records)
    issues = dict(pending=[], uncertain=[], invalid=[])
    for record in records:
        key = record["id"]
        row = rows[key]
        status = row["status"]
        if status in ("pending", "uncertain"):
            issues[status].append(key)
            continue
        try:
            valid = _signed(row, output, _local(corpus, record["truth"]).read_bytes())
        except ERRORS:
            valid = False
        if not valid:
            issues["invalid"].append(key)
        record.update({field: value for field, value in row.items() if field != "note"})
    manifest = dict(
        protocol_sha256=_digest(raw),
        judgments_sha256=_digest(judgments),
        records=records,
    )
    return manifest, issues


def validated_manifest(protocol: Path, corpus: Path, output: Path) -> dict:
    """Recheck the signed manifest without writes, raising ValueError on drift."""
    try:
        output = output.resolve()
        manifest, issues = _evaluate(protocol, corpus.resolve(), output)
        saved = json.loads(_local(output, "manifest.json").read_bytes())
        if saved == manifest and not any(issues.values()):
            return manifest
    except ERRORS:
        pass
    raise ValueError("Revisione assente, incompleta o modificata.")


def _prepare(protocol, corpus, output):
    records = list(_records(json.loads(protocol.read_bytes()), corpus))
    output.mkdir(parents=True, exist_ok=True)
    corrections = output / "corrections"
    if corrections.resolve() != corrections:
        raise ValueError
    corrections.mkdir(exist_ok=True)
    path = output / "giudizi.csv"
    if path.exists():
        _read_csv(_local(output, path.name).read_bytes(), records)
    else:
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, quoting=csv.QUOTE_ALL)
            writer.writeheader()
            writer.writerows(dict(id=r["id"], status="pending") for r in records)

    def link(name):
        return quote(Path(os.path.relpath(corpus / name, output)).as_posix())

    cards = []
    for r in records:
        ref = _local(corpus, r["truth"]).read_bytes()
        if _digest(ref) != r["truth_sha256"]:
            raise ValueError
        cards.append(
            dict(
                id=r["id"],
                name=r["file"],
                image=link(r["file"]),
                source=link(r["truth"]),
                truth=json.loads(ref),
            )
        )
    payload = json.dumps([FIELDS, cards]).replace("<", r"\u003c")
    _write(output / "index.html", PAGE.replace("/*DATA*/", payload))
    print("44 schede pronte. Apri index.html.")


def _write(path, text):
    """Replace the directory entry without following existing links."""
    temp = path.with_suffix(".tmp")
    with temp.open("x", encoding="utf-8") as stream:
        stream.write(text)
    temp.replace(path)


def _check_destination(output):
    """Only replace review files generated by this tool."""
    index = output / "index.html"
    if index.exists():
        html = _local(output, index.name).read_text(encoding="utf-8")
        if "<title>Revisione dei riferimenti · SDM</title>" not in html:
            raise ValueError
    for name, keys in (
        ("manifest.json", {"protocol_sha256", "judgments_sha256", "records"}),
        ("esito.json", {"valid"}),
    ):
        if (output / name).exists():
            saved = json.loads(_local(output, name).read_bytes())
            if (
                not index.exists()
                or not isinstance(saved, dict)
                or not keys <= saved.keys()
            ):
                raise ValueError


def main(argv=None):
    """Run the offline review command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "validate"])
    for name in ("protocol", "corpus", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        corpus, output = args.corpus.resolve(), args.output.resolve()
        if output.is_relative_to(corpus) or args.protocol.resolve().parent == output:
            raise ValueError
        _check_destination(output)
        if args.command == "prepare":
            _prepare(args.protocol, corpus, output)
            return 0
        _local(output, "index.html")
        target = output / "manifest.json"
        try:
            manifest, issues = _evaluate(args.protocol, corpus, output)
        except ERRORS:
            target.unlink(missing_ok=True)
            _write(
                output / "esito.json", json.dumps({"valid": False, "error": "input"})
            )
            raise
        valid = not any(issues.values())
        _write(output / "esito.json", json.dumps(dict(valid=valid, **issues), indent=2))
        if valid:
            _write(target, json.dumps(manifest, indent=2))
        else:
            target.unlink(missing_ok=True)
        print(
            f"{len(issues['pending'])} pendenti, {len(issues['uncertain'])} incerti, "
            f"{len(issues['invalid'])} non validi."
        )
        return int(not valid)
    except ERRORS:
        print("Verifica fallita. Controlla percorsi, impronte, protocollo e CSV.")
        return 2


PAGE = r"""<!doctype html>
<html lang="it"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';
style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src file:;
base-uri 'none'; form-action 'none'">
<title>Revisione dei riferimenti · SDM</title>
<style>
*{box-sizing:border-box}
body{margin:auto;max-width:1640px;padding:1rem;background:#f2f5f6;
font:1rem/1.45 system-ui;color:#162e40;overflow-wrap:anywhere}
h1,h2,p{margin:0 0 .45rem}h1{font-size:1.55rem}h2{font-size:1.1rem}
nav,header,section,footer{display:flex;align-items:center;gap:.7rem;
flex-wrap:wrap;margin:.6rem 0}
header,section{justify-content:space-between}
article,footer{background:white;padding:.9rem;border:1px solid #d5e0e5;
border-radius:.6rem;min-width:0}
main{display:grid;grid-template-columns:1fr 1fr;gap:.7rem}
button,input,textarea,select{font:inherit;padding:.45rem;border-radius:.3rem;
border:1px solid #648093;max-width:100%;background:white;color:inherit}
input,textarea,select{display:block}
label{min-width:0}button,select{cursor:pointer}
button:hover,a:hover{color:#006956}button:disabled{opacity:.5}
#save,#confirm{background:#005e50;color:white}
a{color:#005a86}#picture,pre{height:48vh;overflow:auto;margin:0}
pre{white-space:pre-wrap;font:1rem/1.45 monospace}
img{display:block;width:100%}img.big{width:200%}
#message{font-weight:bold}#digest{font-family:monospace}
#jump{flex:1;min-width:10rem}#correction{flex-basis:100%}
[hidden]{display:none}
@media(max-width:750px){main{grid-template-columns:100%}#jump{flex-basis:100%}}
</style>
<header><h1>Revisione dei riferimenti</h1>
<label>Riprendi da CSV<input type="file" id="resume" accept=".csv"></label>
<button id="save">Scarica giudizi.csv</button></header>
<p>1. Confronta il file con il riferimento.
2. Firma e scegli l’esito. Se hai dubbi, scegli «Incerto».
3. Scarica il CSV nella cartella review prima di chiudere.</p>
<div id="message" role="status">Le modifiche restano in memoria fino al download.</div>
<nav aria-label="Schede">
<button id="prev">Indietro</button><select id="jump" aria-label="Vai alla scheda">
</select><button id="next">Avanti</button><b id="number"></b></nav>
<p id="criterion"></p>
<main><article><section>
<a id="original" target="_blank" rel="noopener"></a>
<button id="zoom">Ingrandisci 2×</button></section>
<div id="picture"><img alt="Anteprima del documento">
<p id="pdf">Apri il PDF dal collegamento qui sopra per confrontarlo.</p></div>
</article><article><section><h2>Riferimento</h2>
<a id="source" target="_blank" rel="noopener">Apri JSON originale</a></section>
<pre id="truth"></pre></article></main>
<footer>
<label>Revisore<input id="reviewer" autocomplete="off"></label>
<label>Data<input id="date" type="date"></label>
<label>Esito<select id="status">
<option value="pending">Da esaminare</option><option value="approved">Approvato</option>
<option value="corrected">Corretto</option><option value="uncertain">Incerto</option>
</select></label>
<label>Nota<textarea id="note" rows="2" cols="36"></textarea></label>
<div id="correction" hidden>
<p>Salva una copia corretta del JSON con un nome univoco in review/corrections.
Scegli quella copia e conferma l’impronta. Conserva l’originale.</p>
<section><input type="file" id="file" aria-label="Copia corretta" accept=".json">
<button id="confirm">Conferma correzione</button></section>
<div id="digest"></div></div></footer>
<small><a id="record"></a></small>
<script>
"use strict";
const [fields,cards] = /*DATA*/;
const $ = id=>document.getElementById(id);
const img=document.querySelector("img");
const form=["reviewer","date","note","status"];
const criteria={
  ocr:"Confronta ogni carattere, inclusi numeri e segni.",
  seal:"Verifica il testo del sigillo.",
  formula:"Confronta il LaTeX con simboli, indici e frazioni.",
  spotting:"Verifica il testo e i quattro vertici del quadrilatero in pixel.",
  table:"Controlla celle, valori e unioni di righe e colonne.",
  chart:"Confronta etichette e valori leggibili. Mantieni distinte le stime."
};
let rows=cards.map(c=>({id:c.id,status:"pending"})), pos=0, dirty=false;
for(const c of cards) $("jump").add(new Option("",c.id));
function update(){
  const row=rows[pos];
  $("correction").hidden=row.status!=="corrected";
  $("digest").textContent=row.correction ?
    row.correction+" · SHA-256 "+row.correction_sha256 : "Conferma ancora necessaria";
  $("jump").options[pos].text=(pos+1)+" · "+cards[pos].name+" · "+
    $("status").selectedOptions[0].text;
}
function show(index){
  pos=index;
  const c=cards[pos], pdf=c.name.toLowerCase().endsWith(".pdf");
  $("jump").selectedIndex=pos;
  $("prev").disabled=!pos;
  $("next").disabled=pos===cards.length-1;
  $("number").textContent="Scheda "+(pos+1)+" di "+cards.length;
  $("original").href=c.image;
  $("original").textContent=c.name;
  $("source").href=c.source;
  $("record").href="#"+c.id;
  $("record").textContent="Link alla scheda · ID "+c.id;
  let task=criteria[c.name.split("/")[1]] ||
    (c.name.startsWith("receipts") ? "Confronta totale, decimali e coppie voce-prezzo."
    : "Controlla il contenuto e l’ordine di lettura dei blocchi.");
  if(c.name.includes("cord-test-032")) task+=" Riesamina con cura CORD 032.";
  if(c.name.includes("00795994017065")) task+=" Riesamina i 32 punti stimati.";
  $("criterion").textContent=task;
  $("truth").textContent=JSON.stringify(c.truth,null,2);
  $("truth").scrollTop=$("picture").scrollTop=$("picture").scrollLeft=0;
  $("pdf").hidden=!pdf;
  img.hidden=$("zoom").hidden=pdf;
  img.className="";
  $("zoom").textContent="Ingrandisci 2×";
  if(!pdf) img.src=c.image;
  $("file").value="";
  for(const key of form) $(key).value=rows[pos][key]||"";
  update();
}
$("jump").onchange=()=>show($("jump").selectedIndex);
$("prev").onclick=()=>show(pos-1);
$("next").onclick=()=>show(pos+1);
$("zoom").onclick=()=>{
  $("zoom").textContent=img.classList.toggle("big")?"Adatta":"Ingrandisci 2×";
};
const today=()=>new Date().toLocaleDateString("sv-SE");
function changed(){
  dirty=true;
  $("message").textContent="Modifiche da scaricare in giudizi.csv";
  update();
}
for(const key of form) $(key).oninput=()=>{
  const row=rows[pos];
  row[key]=$(key).value;
  if(key!=="date" && !row.date) row.date=$("date").value=today();
  if(key==="status" && row.status!=="corrected"){
    row.correction=row.correction_sha256=$("file").value="";
  }
  changed();
};
$("file").onchange=()=>{
  rows[pos].correction=rows[pos].correction_sha256="";
  changed();
};
$("confirm").onclick=async()=>{
  const file=$("file").files[0], row=rows[pos];
  if(!file || !file.name.endsWith(".json") || !row.reviewer?.trim()){
    $("message").textContent="Indica il revisore e scegli la copia .json.";
    return;
  }
  try{
    const hash=await crypto.subtle.digest("SHA-256",await file.arrayBuffer());
    if(row!==rows[pos] || file!==$("file").files[0]) return;
    row.correction="corrections/"+file.name;
    row.correction_sha256=Array.from(new Uint8Array(hash),
      b=>b.toString(16).padStart(2,"0")).join("");
    row.date=$("date").value=today();
    changed();
  }catch{
    $("message").textContent="Impronta non disponibile. Riprova in un browser recente.";
  }
};
const unsafe=/^[\s]*[=+@'\-]/;
function quote(value=""){
  const s=unsafe.test(value)?"'"+value:value;
  return '"'+s.replaceAll('"','""')+'"';
}
$("save").onclick=()=>{
  const data=[fields,...rows.map(row=>fields.map(k=>row[k]))];
  const csv=data.map(line=>line.map(quote).join(",")).join("\r\n")+"\r\n";
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
  a.download="giudizi.csv";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  dirty=false;
  $("message").textContent="Controlla la copia più recente in review/giudizi.csv.";
};
function parse(text){
  const cell=/"((?:""|[^"])*)"(,|\r?\n|$)/y;
  let result=[],line=[],at=0;
  while(at<text.length){
    cell.lastIndex=at;
    const match=cell.exec(text);
    if(!match) throw Error();
    at=cell.lastIndex;
    let value=match[1].replaceAll('""','"');
    if(value.startsWith("'") && unsafe.test(value.slice(1))) value=value.slice(1);
    line.push(value);
    if(match[2]!==","){
      if(line.length!==fields.length) throw Error();
      result.push(line);
      line=[];
    }
  }
  if(line.length || result.length!==cards.length+1 ||
     result.shift().some((key,i)=>fields[i]!==key)) throw Error();
  const byId=new Map(result.map(r=>[r[0],Object.fromEntries(
    fields.map((k,i)=>[k,r[i]]))]));
  return cards.map(c=>{
    const row=byId.get(c.id);
    if(!row || !Array.from($("status").options).some(o=>o.value===row.status))
      throw Error();
    return row;
  });
}
$("resume").onchange=async()=>{
  const file=$("resume").files[0];
  $("resume").value="";
  if(!file || (dirty && !confirm("Sostituire le modifiche non scaricate?"))) return;
  try{
    rows=parse(await file.text());
    dirty=false;
    refresh();
    $("message").textContent="Giudizi caricati dal CSV.";
  }catch{
    $("message").textContent="CSV incompatibile. Usa il file di queste schede.";
  }
};
function refresh(){
  cards.forEach((c,i)=>{
    const label=Array.from($("status").options).find(o=>o.value===rows[i].status);
    $("jump").options[i].text=(i+1)+" · "+c.name+" · "+label.text;
  });
  show(Math.max(0,rows.findIndex(r=>r.status==="pending")));
}
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=true;}};
function jumpToRecord(){
  const index=cards.findIndex(c=>c.id===location.hash.slice(1));
  if(index>=0) show(index);
}
window.onhashchange=jumpToRecord;
refresh();
jumpToRecord();
</script></html>"""


if __name__ == "__main__":
    raise SystemExit(main())
