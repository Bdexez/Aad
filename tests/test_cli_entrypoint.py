from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from collector import __main__ as cli_entry
from collector import summary
from collector.main import SCHEMA
from collector.storage import Storage


class UnifiedCliEntryPointTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = pathlib.Path(self.tmp.name) / "metrics.db"
        with Storage(self.db, SCHEMA) as storage:
            storage.ensure_columns(["temp_c"])
            storage.insert_samples([
                {"ts": 1000, "boot_id": "a", "temp_c": 42.0},
                {"ts": 2000, "boot_id": "a", "temp_c": 44.0},
            ])

    def test_help_lists_all_commands(self):
        with redirect_stdout(io.StringIO()) as out:
            cli_entry.main(["--help"])
        text = out.getvalue()
        for cmd in ("run", "doctor", "scan", "label", "report", "analyze", "detect", "export", "features", "backup"):
            self.assertIn(cmd, text)

    def test_dispatches_subcommands_to_modules(self):
        with redirect_stdout(io.StringIO()) as out:
            cli_entry.main(["report", "--db", str(self.db), "--json"])
        self.assertEqual(json.loads(out.getvalue())["samples"]["count"], 2)

        with redirect_stdout(io.StringIO()) as out:
            cli_entry.main(["backup", "--db", str(self.db), "--verify", "--json"])
        self.assertTrue(json.loads(out.getvalue())["ok"])

        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            cli_entry.main(["features", "--db", str(self.db), "--format", "jsonl", "--deltas"])
        self.assertEqual(len(out.getvalue().splitlines()), 2)

        with redirect_stdout(io.StringIO()) as out:
            cli_entry.main(["summary", "--db", str(self.db), "--json"])
        payload = json.loads(out.getvalue())
        self.assertTrue(payload["healthy"])
        self.assertEqual(payload["samples"]["count"], 2)
        self.assertGreater(payload["storage_projection"]["estimated_mib_per_day"], 0)

        with redirect_stdout(io.StringIO()) as out:
            cli_entry.main(["summary", "--db", str(self.db), "--markdown"])
        self.assertIn("# Synthèse AAD — OK", out.getvalue())

    def test_unknown_command_exits_cleanly_with_code_2(self):
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exc:
            cli_entry.main(["does-not-exist"])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("commande inconnue", err.getvalue())

    def test_summary_reads_one_snapshot_while_collection_continues(self):
        dataset_report = summary.dataset_report
        with Storage(self.db, SCHEMA) as active:
            def insert_after_integrity(db, **scope):
                active.insert_samples([{"ts": 2500, "boot_id": "a", "temp_c": 40}])
                active.start_label(1000, "concurrent")
                return dataset_report(db, **scope)

            with patch.object(summary, "dataset_report", insert_after_integrity):
                result = summary.campaign_summary(self.db)
            self.assertEqual(active.count_samples(), 3)
        self.assertEqual(result["integrity"]["counts"]["samples"], 2)
        self.assertEqual(result["samples"]["count"], 2)
        self.assertEqual(result["labels_audit"]["total_windows"], 0)

    def test_every_registered_subcommand_supports_help(self):
        for cmd in cli_entry.COMMANDS:
            with self.subTest(command=cmd), redirect_stdout(io.StringIO()) as out:
                with self.assertRaises(SystemExit) as exc:
                    cli_entry.main([cmd, "--help"])
                self.assertEqual(exc.exception.code, 0)
                self.assertIn(f"usage: python -m collector {cmd}", out.getvalue())

    def test_installed_entrypoint_help_identifies_nested_commands(self):
        with patch.object(cli_entry.sys, "argv", ["/usr/local/bin/aad", "autoencoder", "calibrate", "--help"]):
            with redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as exc:
                cli_entry.main()
        self.assertEqual(exc.exception.code, 0)
        self.assertIn("usage: aad autoencoder calibrate", out.getvalue())


if __name__ == "__main__":
    unittest.main()
