![AAD — Linux telemetry, context included](docs/visuals/cover.svg)

# AAD · Arch Anomaly Detector

**Build a hardware anomaly dataset that explains what the machine was doing.**

AAD collects Linux hardware telemetry, workload context and fault events into a local SQLite database. It is designed for labelled experiments around cooling, airflow and system instability, with a collector that keeps running when an optional source is unavailable.

`Python 3.10+` · `Linux /proc + /sys` · `SQLite WAL` · `No required third-party packages`

[Start collecting](#quick-start) · [Design](#design) · [Readers](#data-sources) · [Full reference](docs/REFERENCE.md)

AAD supports a robust statistical detector and an experimental neural autoencoder for scoring labelled telemetry campaigns.

## What makes the data useful

| Layer | What it records | Why it matters |
| :--- | :--- | :--- |
| **Hardware** | CPU/GPU temperatures, power, utilization and exposed device sensors | Captures the machine's physical response. |
| **Workload context** | CPU/memory pressure, active processes and usage hints | Helps distinguish a demanding workload from an abnormal response. |
| **Fault evidence** | Classified kernel messages and hardware error-counter deltas | Adds evidence beyond temperature thresholds. |
| **Ground truth** | Manually labelled experiment windows | Preserves what was deliberately changed during an experiment. |

## Quick start

From the repository root, using Python 3.10 or later:

```bash
python -m collector --help
python -m collector doctor
python -m collector scan
python -m collector run --db data/metrics.db --period 1.0
```

`--doctor` describes the sources this machine exposes. `--scan` classifies errors from the current boot without starting continuous database collection. Reader availability depends on the hardware, drivers and permissions; RAPL energy readings may require elevated access.

`--period` and `--duration` accept finite, positive seconds. Duration limits and stop signals interrupt the wait between samples, including with long sampling periods.

Annotate an experiment in a second terminal:

```bash
python -m collector.label start baseline -n "normal cooling, usual workload"
python -m collector.label end
python -m collector.label list --all --json
python -m collector.label export --output labels.json
python -m collector.label import labels.json
```

For unattended collection, see the [systemd unit](systemd/aad-collector.service). Optional NVIDIA support uses `nvidia-ml-py`; the rest of the collector can run with the standard library.

`label list --all` includes completed experiments, their boundaries and notes. Empty labels and end times before the start are rejected. Ending several windows validates them together, so an invalid time closes none of them.

Use `aad label start airflow_blocked --latest-boot` or pass `--boot BOOT_ID` to scope an experiment to one boot. Scoped annotations retain their boot ID in exports and merges. Annotations created without a boot ID apply to all boots in their time window.

Use `aad label end --boot BOOT_ID` or `aad label end --latest-boot` to close annotations scoped to that boot.
The same boot filters work with `aad label list` and `aad label export`. Add `--label NAME` to select an annotation name.

## Export a labelled dataset

```bash
python -m collector.export --db data/metrics.db --output data/dataset.csv
python -m collector.export --db data/metrics.db --format jsonl --output data/dataset.jsonl
python -m collector.export --db data/metrics.db --bucket-ms 60000 --output data/minute_avg.csv
python -m collector.export --db data/metrics.db --boot BOOT_ID --columns ts cpu_util mem_used_mb
python -m collector.export --db data/metrics.db --events --severity critical --format jsonl
python -m collector.export --db data/metrics.db --events --latest-boot --format jsonl
```

The export reads a consistent snapshot while collection continues, without modifying or migrating the database. In CSV mode it writes one row per sample and a `labels_json` column containing every matching experiment, its notes and time boundaries; in `--format jsonl` mode it preserves native numeric types and writes matching experiments under `labels`. Use `--bucket-ms` to downsample numeric columns into fixed time-bucket averages inside SQLite, or `--events` (with optional `--source`, `--kind`, `--severity`) to export the discrete fault log. An empty array means no annotation; no label is guessed. Missing measurements become empty CSV cells or JSON `null`.

Use `--since` and `--until` for an inclusive/exclusive range in epoch milliseconds. Output defaults to stdout; `--output` creates a new file and refuses to overwrite an existing one. See the [export reference](docs/REFERENCE.md#exporting-data) for examples.

## Check dataset quality

Check the dataset before exporting or training:

```bash
python -m collector.report --db data/metrics.db
python -m collector.report --db data/metrics.db --boot BOOT_ID --json
python -m collector.report --db data/metrics.db --since 1794300000000 --until 1794386400000
```

The report shows metric completeness, annotation coverage, sample windows per boot, repeated timestamps and grouped fault events. It reads a consistent snapshot without modifying the database; overlapping experiment labels count each sample once. These are data quality facts, not inferred anomaly scores.

Use `--boot`, `--since` and `--until` to check the same boot or inclusive/exclusive time window as an export. Metric coverage and boot summaries are limited to that scope; annotation counts include non-empty experiment windows that intersect the time range. JSON output records the requested bounds in `window` and `boot_id`.

## Explore dataset statistics

Inspect sampling cadence, numeric distributions, constant sensors and experiment shifts before modeling:

```bash
python -m collector.analyze --db data/metrics.db
python -m collector.analyze --db data/metrics.db --compare normal airflow_blocked
python -m collector.analyze --db data/metrics.db --correlate k10temp_tctl --method spearman
python -m collector.analyze --db data/metrics.db --outliers --z-threshold 3.5
python -m collector.analyze --db data/metrics.db --drift --slices 2
python -m collector.analyze --db data/metrics.db --by is_gaming
python -m collector.analyze --db data/metrics.db --check-bounds
python -m collector.analyze --db data/metrics.db --stuck-runs --min-run 30
python -m collector.analyze --db data/metrics.db --missing-blocks --min-missing 5
python -m collector.analyze --db data/metrics.db --changepoints k10temp_tctl --window 30
python -m collector.analyze --db data/metrics.db --lag-correlate k10temp_tctl rapl_pkg_watts --max-lag 10
python -m collector.analyze --db data/metrics.db --thermal-profile k10temp_tctl rapl_pkg_watts
python -m collector.analyze --db data/metrics.db --clipping --clip-pct 10
python -m collector.analyze --db data/metrics.db --collinear --r-threshold 0.95
python -m collector.analyze --db data/metrics.db --event-impact thermal_trip
python -m collector.analyze --db data/metrics.db --core-skew
python -m collector.analyze --db data/metrics.db --event-bursts
python -m collector.analyze --db data/metrics.db --describe-schema
python -m collector.analyze --db data/metrics.db --compare-boots BOOT_A BOOT_B
python -m collector.analyze --db data/metrics.db --check-labels
python -m collector.summary --db data/metrics.db --latest-boot --markdown
python -m collector.html_report --db data/metrics.db --baseline-label normal --output data/report.html
python -m collector.analyze --db data/metrics.db --last-minutes 60 --json
```

The analyzer runs on a read-only SQLite snapshot without migrating the database. It reports per-boot sampling intervals (median, p95, gaps, duplicate timestamps and clock regressions), SQL-computed numeric `min`/`max`/`mean`/`std` with constant-sensor flags, per-label sample and event counts, standardized shifts (`z_shift`) between two labelled experiments, pairwise Pearson correlations (`--correlate`), robust median/MAD + IQR outlier diagnostics (`--outliers`), temporal drift across slices (`--drift`), and label quality audits (`--check-labels`).

## Baseline anomaly detection

Score a target window against a reference baseline and evaluate against ground-truth labels:

```bash
python -m collector.detector --db data/metrics.db --baseline-label normal --since 1794300000000
python -m collector.detector --db data/metrics.db --baseline-label normal --control-for cpu_util --group-by is_gaming --save-model baseline.json
python -m collector.detector --db data/metrics.db --load-model baseline.json --eval-label airflow_blocked --json
python -m collector.detector --db data/metrics.db --baseline-label normal --group-by is_gaming --eval-label airflow_blocked --tune-threshold
python -m collector.detector --db data/metrics.db --baseline-label normal --control-for cpu_util --group-by is_gaming --eval-label airflow_blocked --benchmark
python -m collector.detector --load-model baseline.json --inspect-model
python -m collector.detector --db data/metrics.db --baseline-label normal --baseline-until 1794300000000 --target-label normal --since 1794300000000 --until 1794386400000 --calibrate-quantile 0.99 --json
```

The detector fits a robust per-metric baseline (median/MAD with sample-std fallback, skipping constant sensors), optionally conditioned on a workload/context metric (`--control-for`) via linear-regression residuals so high temperatures under heavy load remain normal while elevated temperatures at idle are flagged. It streams target samples from a read-only snapshot, groups consecutive excursions (`--threshold`, `--min-samples`) into episodes annotated with top contributing sensors and nearby kernel/hardware events (`--event-margin-ms`), supports JSON model persistence (`--save-model`/`--load-model`), reports precision/recall/F1 against `--eval-label`, and calibrates optimal thresholds via `--tune-threshold`.

`--calibrate-quantile` estimates a threshold from scores on a separate normal window. Use the returned `threshold` with the same model and scoring options on a held-out test window.

## Neural anomaly detection

Install the optional NumPy extra and select at least two numeric sensors that vary during normal operation. Use epoch millisecond boundaries from your campaign.

```bash
python -m pip install '.[ml]'
aad autoencoder train --db data/metrics.db --normal-label normal \
  --columns k10temp_tctl cpu_util cpu_freq_avg \
  --train-until 1794300000000 --calibration-until 1794386400000 --output data/autoencoder.json
aad autoencoder score --db data/metrics.db --model data/autoencoder.json \
  --eval-label airflow_blocked --export-scores data/autoencoder-scores.csv
aad autoencoder inspect --model data/autoencoder.json
```

Training learns sensor relationships from complete, normal-labelled readings before `--train-until`. Calibration sets the threshold at the 99th percentile of the reconstruction errors on subsequent normal-labelled readings. Scoring starts at `--calibration-until` by default. The JSON summary reports scoring coverage, and the CSV lists each score and the sensor with the largest standardized reconstruction error. Incomplete readings have blank scores.

Add `--min-samples 3 --max-gap-ms 5000` to group consecutive threshold breaches into episodes. Episode mode processes measurements in acquisition order within each boot and closes a run at a normal or unscored measurement, a clock regression, or a gap larger than the configured maximum. With `--eval-label`, the report includes episode precision and recall alongside evaluation by individual measurement.

Use `--event-margin-ms 5000` with episode scoring to include nearby hardware and kernel events. Use `--export-labels data/candidates.json` to save the detected episodes as boot-scoped candidate annotations for review and `aad label import`. The export defaults to three consecutive anomalous measurements per episode and uses `candidate_anomaly` as the label by default. Within each boot, imported labels apply to all measurements in the exported time interval.

For a comparison with the statistical detector, use the same test window, sensors and annotation. Check scoring coverage alongside F1 and precision-recall AUC. The autoencoder currently has synthetic validation, so detection quality on real campaigns remains to be measured.

Train with `--activation linear` for a PCA reconstruction reference. Use `--decoder-width 8` to add a nonlinear reconstruction layer to the `tanh` model. Compare them on the same sensors, normal windows and calibration quantile.

```bash
aad autoencoder compare --db data/metrics.db --models data/pca.json data/autoencoder.json --eval-label airflow_blocked
```

The comparison uses a single SQLite snapshot and starts at the latest calibration cutoff by default. It reports whether the sensor lists and sampled training and calibration inputs match. Pass `--min-samples` and optionally `--max-gap-ms` to compare models with the same episode grouping rules.

Add `--statistical-model data/baseline.json` to evaluate a saved statistical baseline alongside one or more autoencoders. Set `--statistical-threshold` to the baseline's operating threshold. The default comparison window also respects the statistical model's recorded fitting dates. Use `--since` to select an explicit start.

Use `aad autoencoder calibrate` to update a saved model's threshold on new normal-labelled measurements while keeping its learned weights.

```bash
aad autoencoder calibrate --db data/metrics.db --model data/autoencoder.json \
  --calibration-until 1794472800000 --output data/recalibrated.json
```

By default the new window starts at the previous calibration cutoff. The new model stores the updated cutoff, sample coverage and alert rate.

## Feature engineering export

Export ML-ready CSV/JSONL with per-boot streaming deltas, rates per second (`dX/dt`), rolling mean/std and decoded NVML throttle flags:

```bash
python -m collector.features --db data/metrics.db --deltas --rolling 30 --decode-throttle --split-ratios 0.7 0.15 0.15 --output data/features.csv
```

`--split-ratios` assigns train, validation and test by timestamp across all selected boots. Samples with the same timestamp stay in the same partition. The export writes rows in acquisition order within each boot and resets temporal features when the clock moves backwards.
Use `--max-gap-ms` to reset deltas and rolling windows after a longer sampling gap.
Use `--reset-on-split` to give each partition independent temporal history.

Use `--split-by boot --split-ratios 0.7 0.15 0.15` to hold out entire boots. Ratios apply to the number of boots, ordered by the earliest selected measurement in each boot. When enough boots qualify, each partition with a positive ratio receives at least one boot.

## Back up an active collection

```bash
python -m collector.backup --db data/metrics.db --output data/metrics-backup.db
python -m collector.backup --db data/metrics-backup.db --verify --json
python -m collector.retention --db data/metrics.db --keep-days 30           # dry-run by default
python -m collector.merge --output merged.db part1.db part2.db
```

The SQLite backup includes committed WAL transactions while collection continues, checks the copy and produces a standalone database file. It refuses to overwrite existing files. `--timeout` limits copying (30 seconds by default); pending samples still buffered in RAM are included only after the collector flushes them.

Merge reads each source from one snapshot and publishes the completed database to a new file.

## Design

Each reader owns one source, discovers it during setup and returns a dictionary of values on each tick. A missing source disables itself; read failures are tracked without bringing down the acquisition loop.

Reader declarations are validated at startup. Invalid names, duplicate metric ownership and reserved sample metadata disable the offending reader with a log message. Accepted columns and their types remain fixed for the collection session.

| Decision | Implementation |
| :--- | :--- |
| **Discover sensors by identity** | Resolve hwmon devices by their `name` rather than unstable numeric paths. |
| **Keep labels explicit** | Missing ground truth remains `NULL`; the collector does not guess experiment outcomes. |
| **Handle cumulative counters** | Convert RAPL energy deltas into power, account for wraparound, and reject implausible reset spikes. |
| **Recover current-boot events** | Replay available kernel records and deduplicate them before storage. |
| **Retry failed writes** | Keep pending samples and events in bounded memory queues while SQLite is unavailable. |
| **Isolate invalid readings** | Replace invalid values with `NULL` and preserve healthy metrics in the same batch. |
| **Store locally** | A wide time-series table and SQLite WAL suit a single collector without a database server. |

Samples are flushed after 30 new readings or 30 seconds, including when sampling less frequently. Failed batches are retried at these intervals. Each queue holds up to 10,000 entries; saturation drops the oldest entries and logs the loss. Pending data lives in memory, so a forced exit or shutdown during a persistent storage failure can still lose it. Existing databases are migrated automatically while preserving their rows and sensor columns.

Sensor names remain distinct when hardware labels repeat. Long labels receive a stable hash suffix to fit the 63-character column limit. For hwmon power, discovery prefers a readable average and falls back to an instantaneous input; the selected source stays fixed during collection.

CPU utilization is missing for an interval when a contributing counter moves backwards, rather than recording a false spike. The next interval uses the new baseline; other CPUs and metrics continue to be collected.

## Data sources

| Source group | Readers |
| :--- | :--- |
| CPU, memory and pressure | `proc`, `psi`, `k10temp`, `rapl` |
| GPU | `nvml` for NVIDIA, `amdgpu` for AMD |
| Board and storage sensors | `gigabyte_wmi`, `nvme`, shared `hwmon` discovery |
| Error evidence | `kmsg`, `errcounters` |
| Workload context | `context` |

The schema separates **samples**, **boots**, **events** and **labels**. Columns evolve with discovered readers; unavailable readings remain missing rather than invented values. Each newly collected event records its boot. An event export filtered by boot includes events with that recorded ID. See [schema.sql](schema.sql) and the [reader catalogue](docs/REFERENCE.md#-what-each-reader-collects).

Each sample has its own `sample_id`; its `ts` remains the original epoch timestamp in milliseconds. Equal timestamps and clock corrections retain every measurement. Older databases receive an atomic, one-time table migration on first use.

## Verification

```bash
python -m unittest discover -s tests -t .
```

The suite exercises fake `/proc` and `/sys` trees, sensor discovery, counter wraparound, kernel events, real SQLite lock contention, legacy migrations, write retries, buffer limits and collection deadlines without requiring the matching hardware.

[GitHub Actions](.github/workflows/tests.yml) runs the suite on Linux with Python 3.10 through 3.15 for every push and pull request.

## Explore the implementation

| Entry point | Responsibility |
| :--- | :--- |
| [`collector/__main__.py`](collector/__main__.py) | Unified CLI dispatcher (`python -m collector <command>`) |
| [`collector/main.py`](collector/main.py) | Acquisition loop and reader lifecycle |
| [`collector/readers/`](collector/readers/) | Source-specific discovery and reads |
| [`collector/errors.py`](collector/errors.py) | Kernel fault classification rules |
| [`collector/storage.py`](collector/storage.py) | SQLite schema evolution, batching, events and labels |
| [`collector/label.py`](collector/label.py) | Experiment annotation CLI |
| [`collector/export.py`](collector/export.py) | Read-only CSV/JSONL, downsampled and events export |
| [`collector/features.py`](collector/features.py) | Streaming ML feature engineering (deltas, rolling stats, throttle flags) |
| [`collector/report.py`](collector/report.py) | Dataset completeness and annotation coverage |
| [`collector/summary.py`](collector/summary.py) | One-command campaign health, integrity and storage growth projection |
| [`collector/html_report.py`](collector/html_report.py) | Standalone offline HTML campaign report with SVG sparklines |
| [`collector/analyze.py`](collector/analyze.py) | Exploratory statistics, cadence, drift, outliers and label audits |
| [`collector/detector.py`](collector/detector.py) | Zero-dependency explainable baseline anomaly detector |
| [`collector/autoencoder.py`](collector/autoencoder.py) | Chronological model training, calibration and scoring with optional NumPy |
| [`collector/backup.py`](collector/backup.py) | Consistent backup and read-only verification |
| [`collector/retention.py`](collector/retention.py) | Safe database pruning with dry-run default |
| [`collector/merge.py`](collector/merge.py) | Safe multi-database consolidation with schema union |

Coverage is hardware-dependent. Software counters cannot expose every physical failure, and heuristic workload labels need interpretation. The [complete reference](docs/REFERENCE.md) documents measurement limits, experiment protocols and machine-specific coverage.
