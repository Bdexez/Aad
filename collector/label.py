"""Annotation manuelle des expériences.

Le collector produit des séries ; ce module produit la seule chose qu'aucun
capteur ne donne : la vérité terrain. Sans elle on n'a qu'un détecteur
non supervisé qu'on ne peut pas évaluer.

    python -m collector.label start airflow_blocked -n "grille avant obstruée"
    python -m collector.label list
    python -m collector.label end

`end` sans argument ferme tous les labels ouverts — le cas courant après une
expérience où l'on a oublié de noter l'id.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import nullcontext
import datetime as dt
import json
import pathlib
import sqlite3

from .database import label_record, label_rows, read_snapshot, resolve_boot_id, stage_database
from .export import _output, _read_json
from .main import SCHEMA, now_ms
from .storage import Storage

#: Indicatif, pas contraignant : un label hors liste est accepté (avec un
#: avertissement). Figer le vocabulaire trop tôt empêcherait de nommer
#: l'anomalie qu'on n'avait pas prévue — qui est justement celle qui compte.
KNOWN_LABELS = (
    "normal",
    "fan_curve_low",
    "airflow_blocked",
    "oc_unstable",
    "stress_ng",
    "gaming",
)


def human(ts_ms: int | None) -> str:
    if ts_ms is None:
        return "en cours"
    try:
        return dt.datetime.fromtimestamp(ts_ms / 1000).strftime("%Y-%m-%d %H:%M:%S")
    except (OSError, OverflowError, ValueError):
        return f"{ts_ms} ms"


def main(argv: Sequence[str] | None = None, *, prog: str | None = None) -> None:
    ap = argparse.ArgumentParser(prog=prog, description="Annotation des expériences (table labels)")
    ap.add_argument("--db", default="data/metrics.db")
    ap.add_argument("--schema", type=pathlib.Path, default=SCHEMA)
    sub = ap.add_subparsers(dest="command", required=True)

    start = sub.add_parser("start", help="ouvrir une fenêtre labellisée")
    start.add_argument("label")
    start.add_argument("-n", "--notes", default="")
    scope = start.add_mutually_exclusive_group()
    scope.add_argument("--boot", dest="boot_id", help="appliquer l'annotation à ce boot uniquement")
    scope.add_argument("--latest-boot", action="store_true", help="appliquer l'annotation au boot le plus récent")

    end = sub.add_parser("end", help="fermer une fenêtre (toutes si id omis)")
    end.add_argument("id", nargs="?", type=int)
    scope = end.add_mutually_exclusive_group()
    scope.add_argument("--boot", dest="boot_id", help="fermer les fenêtres propres à ce boot")
    scope.add_argument("--latest-boot", action="store_true", help="fermer les fenêtres propres au boot le plus récent")

    listing = sub.add_parser("list", help="lister les fenêtres ouvertes")
    listing.add_argument("--all", action="store_true", help="inclure les fenêtres terminées")
    listing.add_argument("--label", help="filtrer sur un nom de label exact")
    listing.add_argument("--json", action="store_true", help="sortie JSON pour les scripts")

    note = sub.add_parser("note", help="mettre à jour les notes d'une fenêtre existante")
    note.add_argument("id", type=int)
    note.add_argument("-n", "--notes", required=True)

    delete = sub.add_parser("delete", help="supprimer une fenêtre créée par erreur")
    delete.add_argument("id", type=int)

    exp = sub.add_parser("export", help="exporter toutes les fenêtres en JSON portable")
    exp.add_argument("--output", default="-", help="nouveau fichier JSON, ou - pour stdout")

    imp = sub.add_parser("import", help="importer des fenêtres depuis un fichier JSON (idempotent)")
    imp.add_argument("path", type=pathlib.Path)

    args = ap.parse_args(argv)
    if args.command in ("start", "end") and args.boot_id is not None:
        args.boot_id = args.boot_id.strip()
        if not args.boot_id:
            ap.error("--boot ne peut pas être vide")
    if args.command == "start":
        args.label = args.label.strip()
        if not args.label:
            ap.error("le label ne peut pas être vide")
    elif args.command != "import":
        if not pathlib.Path(args.db).is_file():
            ap.error(f"base introuvable: {args.db}")
        if args.command in ("end", "note", "delete") and args.id is not None and args.id <= 0:
            ap.error("l'identifiant du label doit être > 0")
    try:
        if args.command == "import":
            entries = _read_json(args.path)
            if not isinstance(entries, list):
                raise ValueError("le fichier JSON doit contenir un tableau de fenêtres")
            destination = pathlib.Path(args.db)
            exists = destination.exists()
            if not exists:
                destination.parent.mkdir(parents=True, exist_ok=True)
            target = nullcontext(destination) if exists else stage_database(destination)
            with target as path, Storage(path, args.schema) as storage:
                inserted, skipped = storage.import_labels(entries)
            print(f"{inserted} label(s) importé(s), {skipped} doublon(s) ignoré(s)")
            return

        if args.command in ("list", "export"):
            exporting = args.command == "export"
            with read_snapshot(args.db) as conn:
                rows = label_rows(
                    conn, include_closed=exporting or args.all, label=None if exporting else args.label,
                    include_boot=True,
                )
            if exporting:
                payload = [label_record(row, include_id=False) for row in rows]
                with _output(args.output) as stream:
                    stream.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
                    stream.flush()
            elif args.json:
                print(json.dumps([label_record(row) for row in rows], ensure_ascii=False, indent=2))
            else:
                if not rows:
                    print("aucun label" if args.all else "aucun label ouvert")
                for label_id, start_ts, end_ts, label, notes, boot_id in rows:
                    scope_text = f"  boot={boot_id}" if boot_id is not None else ""
                    print(f"#{label_id}  {human(start_ts)} → {human(end_ts)}  {label}  {notes}{scope_text}")
            return

        boot = (
            resolve_boot_id(args.db, boot_id=args.boot_id, latest_boot=args.latest_boot)
            if args.command in ("start", "end") else None
        )
        with Storage(args.db, args.schema) as storage:
            if args.command == "start":
                if args.label not in KNOWN_LABELS:
                    print(f"note: '{args.label}' hors liste ({', '.join(KNOWN_LABELS)})")
                label_id = storage.start_label(now_ms(), args.label, args.notes, boot_id=boot)
                print(f"label {label_id} ouvert: {args.label}")
            elif args.command == "end":
                closed = storage.end_label(now_ms(), args.id, boot_id=boot)
                print(f"{closed} label(s) fermé(s)")
            elif args.command == "note":
                if not storage.update_label_notes(args.id, args.notes):
                    raise ValueError(f"label #{args.id} introuvable")
                print(f"notes du label #{args.id} mises à jour")
            elif args.command == "delete":
                if not storage.delete_label(args.id):
                    raise ValueError(f"label #{args.id} introuvable")
                print(f"label #{args.id} supprimé")
    except (ValueError, OSError, sqlite3.Error) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
