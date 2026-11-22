"""Point d'entrée CLI unifié : `python -m collector <commande> [options]`."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
import sys

from . import (
    analyze,
    autoencoder,
    backup,
    detector,
    export,
    features,
    html_report,
    label,
    main as collect_main,
    merge,
    report,
    retention,
    summary,
)

COMMANDS: dict[str, tuple[str, Callable[..., None]]] = {
    "run": ("lancer la collecte continue", collect_main.main),
    "doctor": ("diagnostiquer les capteurs et sources d'erreurs",
               lambda argv, prog: collect_main.main(["--doctor", *argv], prog=prog)),
    "scan": ("classer les erreurs noyau du boot courant",
             lambda argv, prog: collect_main.main(["--scan", *argv], prog=prog)),
    "summary": ("synthèse globale d'intégrité et de qualité de la base", summary.main),
    "label": ("gérer les annotations d'expériences", label.main),
    "report": ("rapport de complétude du dataset", report.main),
    "html-report": ("générer un rapport HTML autonome avec sparklines SVG", html_report.main),
    "analyze": ("analyse exploratoire (cadence, stats, corrélations, dérive)", analyze.main),
    "detect": ("détecteur statistique d'anomalies et calibration", detector.main),
    "autoencoder": ("entraîner et évaluer un détecteur neuronal", autoencoder.main),
    "export": ("exporter mesures (CSV/JSONL/downsampled) ou événements", export.main),
    "features": ("exporter des features temporelles dérivées pour le ML", features.main),
    "backup": ("sauvegarder ou vérifier une base SQLite active", backup.main),
    "prune": ("purger les anciennes données (dry-run par défaut)", retention.main),
    "merge": ("fusionner plusieurs bases SQLite AAD", merge.main),
}


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    prog = "aad" if sys.argv and Path(sys.argv[0]).stem == "aad" else "python -m collector"
    if not args or args[0] in ("-h", "--help"):
        parser = argparse.ArgumentParser(
            prog=prog,
            description="AAD — Arch Anomaly Detector CLI unifié",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="Commandes disponibles :\n" + "\n".join(
                f"  {name:10} {desc}" for name, (desc, _) in COMMANDS.items()
            ),
        )
        parser.print_help()
        return

    command, rest = args[0], args[1:]
    entry = COMMANDS.get(command)
    if entry is None:
        available = ", ".join(COMMANDS)
        print(f"erreur: commande inconnue {command!r} (attendu : {available})", file=sys.stderr)
        raise SystemExit(2)
    _, handler = entry
    handler(rest, prog=f"{prog} {command}")


if __name__ == "__main__":
    main()
