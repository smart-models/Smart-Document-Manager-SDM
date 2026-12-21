"""Optional RAG conversion; OCR tools keep their existing behavior."""

import asyncio
import json
from urllib.parse import urlencode

from mcp.server import MCPServer

from ocr_mcp.chunk_limits import check_arguments, rag_result
from ocr_mcp.errors import ToolError, error_result
from ocr_mcp.formatting import flagged_pages, partial_reasons
from ocr_mcp.inputs import prepare_source
from ocr_mcp.rag_contract import CreateRagChunksInput, RagToolResult
from ocr_mcp.responses import validate_payload
from ocr_mcp.tools.health import require_healthy

STORED_PARSE_NAMES = ("json_ocr.json", "parsed.json")


async def _stored_parse(key, ctx, accept_truncated):
    """Fetch an archived parse so it never travels through the client's output.

    A model that must retype a parse drops fields and changes characters; the
    server-side copy is read as stored, bounded by the MCP result limit.
    """
    if key.rsplit("/", 1)[-1] not in STORED_PARSE_NAMES:
        raise ToolError("source_key must name a stored json_ocr.json or parsed.json.")
    archive = await ctx.client.request(
        "GET",
        "/storage/archive",
        params={"prefix": key.rpartition("/")[0] + "/"},
        budget=ctx.settings.storage_timeout,
    )
    reasons = partial_reasons(archive["manifest"])
    if reasons and not (accept_truncated and reasons == {"pages_truncated"}):
        raise ToolError(
            "incomplete_ocr: Partial OCR in archive: " + ", ".join(sorted(reasons))
        )
    response = await ctx.client.binary_request(
        "GET",
        "/storage/file",
        params={"key": key, "preview": "false"},
        timeout=ctx.settings.storage_timeout,
        recovery="GET /storage/file?" + urlencode({"key": key, "preview": "false"}),
    )
    try:
        document = json.loads(response.content)
    except ValueError as error:
        raise ToolError("source_key does not hold valid JSON.") from error
    expected = archive["manifest"].get("pages")
    if type(expected) is int and expected > 0:
        pages = document.get("pages") if isinstance(document, dict) else None
        numbers = {
            page["page"]
            for page in (pages if isinstance(pages, list) else [])
            if isinstance(page, dict) and type(page.get("page")) is int
        }
        if (
            not isinstance(pages, list)
            or len(pages) != expected
            or len(numbers) != expected
            or min(numbers) != 1
            or max(numbers) != expected
        ):
            raise ToolError("incomplete_ocr: Stored pages do not match the manifest.")
    if reasons and (
        not isinstance(document, dict) or partial_reasons(document) != reasons
    ):
        raise ToolError(
            "incomplete_ocr: Stored parse does not confirm the page prefix."
        )
    return document


async def _body(params, ctx):
    """Validate exclusive RAG sources and select the matching upstream route.

    Parsed JSON, given or fetched from storage by key, uses /chunk without
    source preparation. Document inputs use /parse/chunks after bounded local
    preparation; mode-specific options cannot silently leak between the forms.
    """
    settings = ctx.settings
    parsed = params.parsed_document is not None
    stored = params.source_key is not None
    byte_sources = sum(
        value is not None
        for value in (
            params.file_path,
            params.image_base64,
            params.pdf_base64,
            params.document_base64,
        )
    )
    if int(parsed) + int(stored) + byte_sources != 1:
        raise ToolError(
            "Supply exactly one source_key, parsed_document, file_path, "
            "image_base64, pdf_base64 or document_base64."
        )
    if params.options.overlap_tokens >= params.options.max_tokens:
        raise ToolError("overlap_tokens must be less than max_tokens.")
    body = {"options": params.options.model_dump()}
    for name in ("source_id", "lang"):
        value = getattr(params, name)
        if value is not None:
            body[name] = value
    if parsed or stored:
        if params.max_pages is not None or params.dpi is not None:
            raise ToolError(
                "max_pages and dpi apply only to document input, not parsed_document."
            )
        document = (
            params.parsed_document
            if parsed
            else await _stored_parse(params.source_key, ctx, params.accept_truncated)
        )
        body.update(parsed_document=document, accept_truncated=params.accept_truncated)
        return "/chunk", body
    if params.accept_truncated:
        raise ToolError("accept_truncated applies only to parsed_document.")
    body.update(await asyncio.to_thread(prepare_source, params, settings))
    for name in ("max_pages", "dpi"):
        value = getattr(params, name)
        if value is not None:
            body[name] = value
    return "/parse/chunks", body


def register(mcp: MCPServer, ctx) -> None:
    """Register optional RAG creation with explicit source and transfer limits."""

    @mcp.tool(
        name="ocr_create_rag_chunks",
        annotations={
            "title": "Create optional RAG chunks",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
    )
    async def create_rag_chunks(params: CreateRagChunksInput) -> RagToolResult:
        """Create deterministic structural RAG chunks, only when requested.

        Document input may persist OCR artifacts when server storage is enabled;
        repeated calls create separate archives. Existing parsed_document input
        performs no archival. Storage headers are not exposed in this tool's
        result envelope.

        Args:
            params: exactly one source_key (stored json_ocr.json or parsed.json
                key from ocr_get_storage_archive: the MCP downloads it, so the
                parse never passes through the client), parsed_document
                (complete /parse JSON), file_path (allowed MCP server file),
                image_base64, pdf_base64 or document_base64 (PDF, image or
                Office bytes).
                filename: optional original name for base64 document storage;
                    file_path supplies its basename automatically.
                options: max_tokens required; strictly/preserve_tables/
                preserve_code_blocks=true, overlap_tokens=0,
                marginal_policy='metadata', table_header_policy='declared'.
                metadata_fields optionally selects exported metadata; id, text,
                and token_count are always emitted.
                source_id/lang: optional caller metadata, never inferred.
                accept_truncated: parsed JSON only, false by default. Accepts
                    a page prefix only. The MCP checks archived sources against
                    their manifest. Generation gaps still fail with incomplete_ocr.
                max_pages/dpi: document source only. response_format: markdown
                or json summary; complete data appears only in structured content.

        Returns:
            {"chunks":[{"id":int,"text":str,"token_count":int,"page":int,
              "pages":[int],"section":str|null,"section_id":str,
              "source_spans":[object],"context_spans":[object],...}]}
            Exact complete closed schema is advertised as outputSchema. Metadata
            stays on each chunk, with no metadata wrapper. Token counts include
            repeated titles and headers, using only the PaddleOCR tokenizer.
            Chunks never carry a mark for a page the parse warned about. With
            parsed_document or source_key the text summary names the pages of
            its layout_low_confidence and table_suspect warnings. Document
            mode returns no parse warnings: with storage enabled read them
            in the archive manifest, otherwise parse first with
            ocr_parse_document and chunk that result as parsed_document.

        Use when: chunking an archived parse by its json_ocr.json key.
        Use when: converting/rechunking saved OCR JSON without another inference.
        Use when: explicitly parsing a PDF directly into a RAG file server-side.
        Don't use when: ordinary OCR was requested; use ocr_parse_document.
        Don't use when: recognizing a crop; use ocr_recognize_image.

        Error Handling:
            One source and valid options required. JSON mode skips model health
            and works on an archive-only API; document mode performs the health
            preflight and is refused there without a POST. Strict protected overflow
            fails atomically; change budget/protection only with user intent.
            Input/output limits return explicit REST recovery, never partial
            chunks or a fictional server file. 503 capacity can be retried
            deliberately. No POST is automatically retried after errors/timeouts.
            Errors carry is_error=true and structured {}. See docs://ocr/reference.
        """
        try:
            path = (
                "/chunk"
                if params.parsed_document is not None or params.source_key is not None
                else "/parse/chunks"
            )
            check_arguments(params, ctx.settings, path)
            path, body = await _body(params, ctx)
            check_arguments(params, ctx.settings, path, prepared=body)
            if path == "/parse/chunks":
                await require_healthy(ctx)
            payload, scope = await ctx.client.chunk_request(path, json=body)
            validate_payload(payload, path)
            parsed = body.get("parsed_document")
            flagged = flagged_pages(
                parsed.get("warnings") if isinstance(parsed, dict) else None
            )
            chunks = payload["chunks"]
            context = chunks[0].get("document_context", {}) if chunks else {}
            prefix = "page_prefix" in (scope, context.get("scope", {}).get("kind"))
            if not context and isinstance(parsed, dict):
                prefix = "pages_truncated" in partial_reasons(parsed)
            return rag_result(
                payload,
                params.response_format,
                ctx.settings,
                path,
                flagged,
                prefix=prefix,
            )
        except Exception as exc:
            return error_result(exc)
