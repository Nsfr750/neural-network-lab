"""Copia nella dist Nuitka i pacchetti site-packages necessari, interpretati.

Invocato dagli script di compilazione dopo la build del launcher:

    python INST/collect_deps.py <dist_dir> <dist_name> [<dist_name> ...]

Perché: compilare migliaia di moduli di terze parti (streamlit, torch, …)
in C++ è lento e fragile; la dist ``--standalone`` mette la sua cartella in
``sys.path``, quindi i pacchetti copiati come dati vengono importati da
filesystem come sotto la ``.venv`` — gli stessi file identici, zero rischi
di incompatibilità del backend C.

Per ogni nome di distribuzione dato calcola la chiusura transitiva delle
dipendenze via ``importlib.metadata``, poi copia per ciascun pacchetto:

- le directory/moduli top-level indicati in ``top_level.txt`` (o il nome
  della distribuzione normalizzato come fallback);
- la directory ``<nome>-<ver>.dist-info`` (serve a
  ``importlib.metadata.version``/``entry_points`` a runtime).
"""

from __future__ import annotations

import importlib.metadata as md
import re
import shutil
import sys
import sysconfig
from pathlib import Path

from packaging.requirements import Requirement


def _dep_name(requirement: str) -> str | None:
    """Nome del pacchetto da una riga ``Requires-Dist`` o None se il marker
    di ambiente esclude la dipendenza su questa piattaforma."""

    try:
        req = Requirement(requirement)
    except Exception:
        req = requirement.split(";")[0].split("[")[0].strip()
        return re.split(r"[<>=!~( ]", req)[0].strip() or None
    if req.marker is not None and not req.marker.evaluate():
        return None
    return req.name


def _closure(roots: list[str]) -> set[str]:
    """Chiusura transitiva dei nomi di distribuzione (normalizzati)."""

    seen: set[str] = set()
    stack = [r.lower() for r in roots]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            continue
        for req in dist.requires or []:
            dep = _dep_name(req)
            if dep:
                stack.append(dep.lower())
    return seen


def _top_levels(dist: md.Distribution) -> list[str]:
    """Moduli top-level di un pacchetto.

    Prima prova ``top_level.txt``; se manca (wheel moderni senza il file,
    es. protobuf → namespace ``google``) deriva i nomi dai primi componenti
    dei file elencati nel RECORD della distribuzione.
    """

    top = dist.read_text("top_level.txt")
    if top:
        names = [line.strip() for line in top.splitlines() if line.strip()]
        if names:
            return names
    names: set[str] = set()
    for f in dist.files or []:
        first = str(f).replace("\\", "/").split("/")[0]
        if first in {".", "..", ""} or first.endswith((".dist-info", ".data")):
            continue
        names.add(first.removesuffix(".py"))
    if names:
        return sorted(names)
    return [dist.metadata["Name"].lower().replace("-", "_")]


def _copy(src: Path, dst: Path) -> None:
    """Copia un file o un albero in dst, saltando i bytecode cache."""

    if not src.exists():
        return
    if src.is_dir():
        shutil.copytree(
            src,
            dst,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def main() -> int:
    """Copia la chiusura delle dipendenze date nella cartella dist."""

    if len(sys.argv) < 3:
        print("Uso: collect_deps.py <dist_dir> <dist_name> [<dist_name> ...]")
        return 2
    dist_dir = Path(sys.argv[1]).resolve()
    site = Path(md.distribution(sys.argv[2]).locate_file("")).resolve()
    if site.name != "site-packages":
        print(f"AVVISO: site-packages non riconosciuta: {site}")

    copied = missing = 0
    for name in sorted(_closure(sys.argv[2:])):
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            missing += 1
            continue
        for top in _top_levels(dist):
            _copy(site / top, dist_dir / top)
            _copy(site / f"{top}.py", dist_dir / f"{top}.py")
        # Metadata: importlib.metadata.version()/entry_points() a runtime.
        for info in site.glob(f"{name.replace('-', '_')}-*.dist-info"):
            _copy(info, dist_dir / info.name)
        for info in site.glob(f"{name}-*.dist-info"):
            _copy(info, dist_dir / info.name)
        copied += 1

    print(f"collect_deps: {copied} pacchetti copiati in {dist_dir}")
    if missing:
        print(f"collect_deps: {missing} dipendenze non installate (saltate)")

    # Stdlib completa: Nuitka include solo i moduli rilevati staticamente dal
    # launcher, ma i pacchetti interpretati importano l'intera libreria
    # standard a runtime (secrets, ssl, multiprocessing, ...).
    stdlib = Path(sysconfig.get_path("stdlib"))
    for item in stdlib.iterdir():
        if item.name in {"site-packages", "test", "idlelib", "turtledemo"}:
            continue
        _copy(item, dist_dir / item.name)
    # Estensioni .pyd e DLL della stdlib (Windows: Lib/../DLLs).
    dlls = stdlib.parent / "DLLs"
    if dlls.is_dir():
        for f in dlls.iterdir():
            if f.suffix.lower() in {".pyd", ".dll"}:
                _copy(f, dist_dir / f.name)
    print(f"collect_deps: stdlib copiata da {stdlib}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
