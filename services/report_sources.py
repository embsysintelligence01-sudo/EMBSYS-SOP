"""Explicit source report references. No recursive dictionary/PDF discovery."""

from pathlib import Path


def source_reports(engine, result, tests=None):
    directory = Path(result.get("directory", "."))
    primary = result.get("pdf") if engine == "releasing" else result.get("report")
    if not primary:
        return []
    primary = Path(primary)
    if not primary.is_absolute():
        primary = directory / primary
    sources = [dict(path=str(primary.resolve()), start_page=0, role=engine)]
    seen = {primary.resolve()}
    if engine == "purity":
        for record in tests or []:
            if record.get("jewel_id") is None and record.get("recording_assignment") == "UNASSIGNED":
                continue
            compact = record.get("compact_report")
            if (
                not compact
                and record.get("jewel_id") is not None
                and record.get("cycle_id")
            ):
                # Live retention may remove its bookkeeping after commit, while
                # the worker retains the original cycle record. Its published
                # location is deterministic; no directory search is needed.
                retained = (
                    directory
                    / ("J" + str(record["jewel_id"]))
                    / record["cycle_id"]
                    / "report.pdf"
                )
                if retained.is_file():
                    compact = str(retained)
            if not compact:
                continue
            path = Path(compact)
            if not path.is_absolute():
                path = directory / path
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            # The compact report's first page repeats the jewel overview already
            # present in the session index. All original evidence pages follow it.
            sources.append(
                dict(path=str(path.resolve()), start_page=1, role="purity-evidence")
            )
    return sources
