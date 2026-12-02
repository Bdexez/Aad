<div align="center">

# 🩺 AAD — Arch Anomaly Detector

**Hardware telemetry at 1 Hz on Linux, to build a labelled dataset and train an
anomaly detector on it.**

<br>

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Linux-FCC624?logo=linux&logoColor=black)
![Storage](https://img.shields.io/badge/storage-SQLite%20(WAL)-003B57?logo=sqlite&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-0%20required-success)

</div>

---

Targets: clogged heatsink, fan curve set too low, blocked airflow, unstable
overclock.

AAD collects and annotates hardware telemetry, checks dataset quality, and
scores recordings with a statistical baseline or an optional neural autoencoder.

<details>
<summary><b>📑 Contents</b></summary>

- [Principle](#principle)
- [Quick start](#-quick-start)
  - [Annotating experiments](#annotating-experiments)
  - [Tests](#tests)
- [Layout](#-layout)
- [Data model](#-data-model)
- [Exporting data](#exporting-data)
- [Dataset quality report](#dataset-quality-report)
- [Backing up during collection](#backing-up-during-collection)
- [What each reader collects](#-what-each-reader-collects)
- [Context](#-context-or-why-this-is-not-a-kaggle-notebook)
- [Experimental protocols](#-experimental-protocols)
- [Error detection](#-error-detection)
- [Known limitations](#-known-limitations)
- [Dependencies](#-dependencies)

</details>

## Principle

A *reader* = one source of metrics. It declares its columns, configures itself at
startup, returns one dict per tick, and **never raises inside `read()`**. The
collector has to survive losing a sensor.

Three rules structure everything else:

> **1. Nothing is hard-coded.**
> hwmon paths are resolved by the contents of the `name` file, never by number
> (`hwmon2` is `k10temp` today and `hwmon4` after the next reboot). The number of
> CPU threads, the RAPL zones and the temperature probes are discovered at
> startup.

> **2. A missing source disables itself, it does not fill the database with NULLs.**
> `setup()` returns `False` and the reader disappears from the schema. The same
> repository runs on a 7600X + RTX 3060 Ti desktop and on a Ryzen laptop with an
> iGPU.

> **3. A label is never guessed.**
> When the information is missing, the column is `NULL`, not `0` — one wrong
> label pollutes the whole downstream dataset.

## 🚀 Quick start

```bash
# What THIS machine makes it possible to measure and detect (run it on each one).
python -m collector.main --doctor

# Classify every error of the current boot, without writing anything to the database.
python -m collector.main --scan

# Collection (without root: everything except RAPL).
python -m collector.main --db data/metrics.db --period 1.0

# With RAPL (energy_uj is 0400).
sudo python -m collector.main --db data/metrics.db --period 1.0

# Short run.
python -m collector.main --db /tmp/trial.db --period 0.5 --duration 30 -v
```

> 🛠️ **As a service**: see [`systemd/aad-collector.service`](../systemd/aad-collector.service).

The unit expects the repository at `/opt/aad`. Install it there before copying
and enabling the service. systemd creates `/var/lib/aad` at startup and preserves
it when the service stops; collection writes to `/var/lib/aad/metrics.db`.
Pass that same `--db` path to annotation, report, export and backup commands
when working with the service's dataset.

### Annotating experiments

This is the project's added value: the ground truth no sensor gives you.

```bash
python -m collector.label start airflow_blocked -n "front intake blocked"
# ... the experiment runs ...
python -m collector.label end
python -m collector.label list
python -m collector.label list --all  # include completed experiments and notes
```

Labels must contain a non-whitespace name. A window may end at its start, but
cannot end before it; closing all open windows is atomic. `list` and `end` reject
a missing database instead of creating an empty one after a path typo.

### Tests

```bash
python -m unittest discover -s tests -t .
```

The tests mount fake `/sys` and `/proc` trees: we check the RAPL wrap without
waiting 4 seconds of load, and the `gigabyte_wmi` discovery without a Gigabyte
board.

## 🗂️ Layout

```
collector/
├─ __main__.py        unified CLI dispatcher (`python -m collector <cmd>`)
├─ main.py            fixed-rate loop, reader lifecycle, --doctor/--scan (--json)
├─ database.py        read-only snapshots and shared time-window SQL helpers
├─ storage.py         SQLite (evolving schema, batching, deduplicated events, labels)
├─ registry.py        sysfs resolution (hwmon by name, tolerant reads)
├─ errors.py          CATALOGUE of detectable errors (data, not code)
├─ label.py           experiment annotation CLI (start/end/list/note/delete/export/import)
├─ report.py          dataset completeness and annotation coverage
├─ html_report.py     standalone offline HTML campaign report with inline SVG sparklines
├─ analyze.py         exploratory stats, cadence, correlations, outliers, drift, bounds, changepoints
├─ detector.py        zero-dependency explainable baseline anomaly detector & tuner
├─ export.py          read-only streaming CSV/JSONL, downsampled and events export
├─ features.py        streaming ML feature engineering (deltas, rolling stats, throttle flags, splits)
├─ backup.py          consistent online backup and read-only verification (--verify)
├─ retention.py       safe database pruning with dry-run default
├─ merge.py           safe multi-database consolidation with schema union
└─ readers/
   ├─ base.py         Reader contract + ReaderState (failures, event channel)
   ├─ kmsg.py         kernel errors (/dev/kmsg or journalctl)
   ├─ errcounters.py  hardware error counters (no root needed)
   ├─ hwmon.py        shared hwmon discovery base
   ├─ k10temp.py      AMD CPU temperatures
   ├─ gigabyte_wmi.py 6 Gigabyte motherboard probes
   ├─ amdgpu.py       AMD GPU/iGPU
   ├─ nvme.py         SSD temperatures
   ├─ nvml.py         NVIDIA GPU (NVML, not nvidia-smi)
   ├─ rapl.py         CPU power derived from energy counters
   ├─ psi.py          Pressure Stall Information
   ├─ proc.py         CPU/memory/frequency from /proc
   └─ context.py      what the machine was doing
schema.sql            invariant skeleton of the database
```

## 🗃️ Data model

**Wide** format: ~50 `REAL` columns, one row per second. 14 days at 1 Hz is
~1.2 M rows; in narrow form (`ts, metric, value`) that would be 60 M for the same
information. Columns are added dynamically (`ALTER TABLE ADD COLUMN` is O(1) in
SQLite), so adding a reader does not break an existing database: older rows
simply carry `NULL`.

Existing databases are migrated before the current schema creates its indexes.
Migration keeps recorded samples, events, labels and discovered sensor columns.
Samples use `sample_id` as their primary key; `ts` stays an indexed epoch timestamp
in milliseconds. Multiple samples may share a timestamp, including across boots.
Migrating a database whose `ts` was the primary key rebuilds the table atomically
once, preserving sensor types, defaults, explicit indexes and triggers. This
requires temporary disk space for the copied table and its indexes.
The schema is rechecked under the write lock, so competing startups cannot
rebuild a table from an outdated list of sensor columns.

| Table       | Role                                                                      |
|-------------|---------------------------------------------------------------------------|
| `samples`   | the series, one row per tick, indexed by `(boot_id, ts)`                  |
| `boots`     | a boot = a context (renumbered paths, RAPL counters reset)                |
| `events`    | discrete events: WHEA, MCE, OOM, GPU reset, reader failure                |
| `labels`    | hand-annotated experiment windows                                         |

New events carry the collector's `boot_id`. During migration, historical events
keep an empty boot field. Boot-scoped reports and event impact analyses retain
the timestamp-based fallback for those historical rows. The event export can
filter explicitly recorded provenance with `--events --boot BOOT_ID`.

> 💡 **SQLite and not PostgreSQL** — a single writer, local, no network, no
> concurrency. In WAL mode, SQLite handles 1 Hz without breaking a sweat and the
> backup API can produce a standalone copy while collection continues. Postgres
> here would be gratuitous complexity.

### Collection reliability

Samples are flushed after 30 new readings or 30 seconds, whichever comes first.
The flush deadline is independent of the sampling period: with `--period 60`,
the first sample can be written after 30 seconds without taking another sample.
On a write failure, the batch stays in memory and retries follow the same
cadence. Kernel events also queue during storage failures, keeping their original
timestamps and deduplication keys; a storage failure does not disable a healthy
reader.

The sample and event queues each hold at most 10,000 entries. Saturation drops
the oldest entries and logs the loss. These queues are not persisted: an abrupt
exit loses pending data. Shutdown makes a final write attempt, reports unwritten
entries, and closes resources even when SQLite is still unavailable.
An interrupted sample transaction is rolled back before shutdown retries the
pending batch, so a partial insert does not block the final write or duplicate
samples on retry.

`--period` and `--duration` must be finite and strictly positive. Duration limits
and stop signals wake the wait between samples; an in-progress reader or SQLite
operation must still return before shutdown finishes. Slow reads reschedule the
next tick instead of generating a burst of catch-up samples.

Invalid metric values (including non-finite numbers, unsupported objects and
integers outside SQLite's signed 64-bit range) become `NULL`. Healthy fields in
the same sample remain available. Text fields accept strings or `NULL`; numeric
fields accept numbers or `NULL`. Per-core columns retain the kernel CPU IDs even
when the online CPUs are not numbered consecutively. The discovered schema stays
fixed for the lifetime of the collector.

CPU utilization checks each contributing `/proc/stat` counter before deriving a
delta. A counter that moves backwards makes that CPU's interval `NULL` and
establishes a fresh baseline, even if its total increased. Missing CPUs also
need a fresh baseline when they return. Other CPUs and metrics remain available;
guest time is already included in user/nice time and is not counted twice.

### Exporting data

```bash
python -m collector.export --db data/metrics.db --output data/dataset.csv
python -m collector.export --db data/metrics.db --boot BOOT_ID \
  --since 1794300000000 --until 1794386400000 \
  --columns sample_id ts cpu_util mem_used_mb
```

The CSV contains the selected columns, followed by `labels_json`. By default,
all sample columns are included. `NULL` metrics become empty cells. Text is
quoted by the CSV encoder, including commas, quotes, newlines and Unicode.

`labels_json` is an array of objects with `id`, `label`, `notes`, `ts_start` and
`ts_end`. All overlapping experiment windows are preserved without duplicating
sample rows. A label applies on `[ts_start, ts_end)`; an open window has no upper
bound. No matching annotation produces `[]`, never an inferred `normal` label.
The range filters follow the same inclusive/exclusive convention.

Output is ordered by timestamp and sample identity. It is read from one SQLite
snapshot, so changes to samples or labels during export do not mix different
database states. Rows stream to the destination; Python does not load the whole
dataset into memory. Old databases are read without migration. The exporter
requires no third-party dependencies or SQLite JSON extension.

Without `--output`, CSV goes to stdout and the row count to stderr. A named
destination must be a new file; existing files, including the source database,
are never overwritten. Failed exports and Ctrl+C remove the file created by
that invocation. A long-running snapshot can keep the collector's WAL file
from shrinking until the export finishes.

### Dataset quality report

```bash
python -m collector.report --db data/metrics.db
python -m collector.report --db data/metrics.db --boot BOOT_ID --json
python -m collector.report --db data/metrics.db \
  --since 1794300000000 --until 1794386400000 --json
```

The report counts non-NULL values for each metric, including legitimate zeroes
and empty strings. Coverage on an empty dataset is undefined (`null` in JSON).
Annotation coverage uses the same `[start, end)` windows as export and counts
overlapping labels once per sample. Boot summaries include sample windows and
repeated timestamps; events are grouped by source, kind and severity.

Optional `--boot`, `--since` and `--until` filter the report. `--boot` scopes
samples, metric coverage and boot summaries to a single `boot_id`, matching
`collector.export`; events and labels remain scoped by `--since`/`--until`.
`--since` and `--until` use epoch milliseconds and select `[since, until)`;
either bound can be omitted. With a time filter, label counts include non-empty
windows that intersect the requested interval, including windows that began
earlier or have no samples. The open count describes windows still open in the
stored snapshot. Without a time filter, all stored labels are counted. The JSON
`window` object records both requested bounds (`null` for an omitted bound) and
`boot_id` records the requested boot filter; a text report prints them when
active. Reversed or empty ranges are rejected.

All sections use one read-only snapshot and SQL aggregations. Samples are not
loaded into Python memory, legacy schemas are not migrated, and no `normal`
label or anomaly score is inferred. Completeness measures availability, not
sensor accuracy.

### Exploratory dataset analysis

```bash
python -m collector.analyze --db data/metrics.db
python -m collector.analyze --db data/metrics.db --boot BOOT_ID --gap-factor 2.5 --json
python -m collector.analyze --db data/metrics.db --compare normal airflow_blocked
python -m collector.analyze --db data/metrics.db --correlate k10temp_tctl --min-pairs 10
```

`collector.analyze` inspects a read-only SQLite snapshot without migrating the
database:

- **Cadence per boot**: sample count, interval count, `min`/`median`/`p95`/`max`/`mean`
  inter-sample intervals in ms, duplicate timestamps (`dt == 0`), clock
  regressions (`dt < 0`) and gaps (`dt > gap_factor * median_dt_ms`).
- **Numeric metric statistics**: SQL-computed `present`, `missing`, `coverage_pct`,
  `min`, `max`, `mean`, sample `std` (`ddof=1`, `null` for `n < 2`) and
  `is_constant` to flag stuck sensors. Text columns are excluded.
- **Label summary**: per-label window counts, open windows, closed duration,
  deduplicated sample counts and event counts.
- **Label comparison (`--compare BASELINE TARGET`)**: compares numeric metrics
  between two labelled experiments, reporting `delta_mean`, standardized shift
  `z_shift = (target_mean - baseline_mean) / baseline_std`, and
  `overlap_samples` so mixed windows are visible immediately.
- **Pairwise Pearson / Spearman correlation (`--correlate COLUMN`)**: computes
  pairwise `r` and `r_squared` over non-NULL intersections (`--min-pairs`,
  default 3), ranked by `|r|`. Supports `--method pearson` (default, 2-pass SQL)
  and `--method spearman` (average-rank correlation for non-linear monotonic
  curves).
- **Robust outlier diagnostics (`--outliers`)**: computes `p25`, `median`, `p75`,
  `iqr`, `mad` and flags values exceeding `--z-threshold` (default 3.5) under
  the Iglewicz-Hoaglin modified z-score (`--columns` restricts the check).
- **Extended quantiles & skewness (`--quantiles`)**: computes `p05`, `p25`,
  `p50`, `p75`, `p95`, `p99`, `iqr` and sample Fisher-Pearson `skewness` per
  numeric metric.
- **Label quality audit (`--check-labels`)**: lists empty windows, open windows,
  windows with zero matching samples, window overlaps (distinguishing same-label
  from cross-label overlaps) and multi-label sample counts. The JSON report
  identifies labels that apply to samples from multiple boots in the selected window.
- **Temporal drift (`--drift`)**: splits the observed time span into `--slices`
  equal windows (default 2) and ranks numeric metrics by standardized shift
  between the first and last slices.
- **Additional diagnostics**: context grouping (`--by COLUMN`), physical bounds
  (`--check-bounds`), frozen sensors (`--stuck-runs`), contiguous NULL blocks
  (`--missing-blocks`), O(N) Welch changepoints (`--changepoints COLUMN`),
  collinearity (`--collinear`, supports `--method`), lagged cross-correlation
  (`--lag-correlate TARGET SOURCE`), sensor clipping (`--clipping`), effective
  thermal resistance OLS (`--thermal-profile TEMP POWER`), boot comparison
  (`--compare-boots A B`), inter-boot ANOVA stability (`--boot-stability`),
  linear hourly trend (`--trend`), pre/post event impact (`--event-impact KIND`),
  per-core CPU skew (`--core-skew`), event burst clustering (`--event-bursts`),
  and data dictionary (`--describe-schema`). All read-only tools also accept
  `--latest-boot` and `--last-minutes`.

### Baseline anomaly detector

```bash
python -m collector.detector --db data/metrics.db --baseline-label normal --since 1794300000000
python -m collector.detector --db data/metrics.db --baseline-label normal --control-for cpu_util --group-by is_gaming --save-model baseline.json
python -m collector.detector --db data/metrics.db --load-model baseline.json --eval-label airflow_blocked --json
python -m collector.detector --db data/metrics.db --baseline-label normal --eval-label airflow_blocked --tune-threshold
python -m collector.detector --db data/metrics.db --baseline-label normal --control-for cpu_util --group-by is_gaming --eval-label airflow_blocked --benchmark
python -m collector.detector --load-model baseline.json --inspect-model
```

`collector.detector` fits a per-metric robust reference (`median` / `MAD`,
falling back to `mean` / `std`, skipping constant sensors) on a baseline label
or time/boot window, streams target samples from a read-only snapshot, and
groups consecutive excursions (`max |z| >= --threshold` for at least
`--min-samples` ticks) into episodes annotated with their top contributing
sensors and nearby `events` within `--event-margin-ms` (default 5000 ms).
Boot changes, clock regressions and unscored ticks break episodes and reset score smoothing.
Use `--max-gap-ms` to apply the same boundary after a long sampling gap in
detection, threshold tuning and benchmarks.
Passing `--control-for COLUMN` fits a linear baseline per sensor against the
selected workload/context metric and scores residuals instead of raw values.
Models can be saved and reused via `--save-model` / `--load-model`. Passing
`--eval-label` computes sample-level `tp`, `fp`, `fn`, `tn`, `precision`,
`recall` and `f1`. The JSON report counts measurements that received a score
and reports unscored positives. Top-level F1 uses the full target, treating
unscored rows as negative predictions. `scored_only` reports the confusion
metrics for rows with scores. ROC-AUC and average precision use scored rows.
`false_positive_rate` is the fraction of evaluated negatives that raised an alert.
`--max-fpr 0.01` limits F1-based threshold selection and benchmarking to
thresholds with at most 1% false positives. The full grid remains available
when every tested threshold exceeds the limit or the target has no evaluated negatives.
With `--negative-label`, detection, threshold tuning and benchmarks evaluate
rows carrying exactly one of the positive and negative labels. The reports
count unlabelled and conflicting rows separately.
`--exclude-label` removes matching rows from a newly fitted reference and from
normal quantile calibration. Standard detection still scores the full target.
An episode matches a ground-truth window when a sample in that episode carries
the evaluation label for that window.
Candidate annotations written by `--export-labels` retain the detected episode's boot.
`--export-scores` includes `sample_id` for joining scores to the original measurements.
`--include-residuals` adds signed per-sensor z-scores to that CSV, including
measurements whose direction contributes zero to the aggregate score.
`--check-model` reports schema compatibility and finite observation counts in the target window.
Detection reports list the fitted sensors and fingerprint the scoring mask in
acquisition order within each boot.
Use `--by-boot` for coverage and alert rates for each boot. JSON evaluation
includes sample classification metrics for each boot.

### Neural autoencoder

The optional `ml` extra supplies NumPy for `aad autoencoder`. The model
standardizes each selected metric using training data and reconstructs the
standardized vector through a dense `tanh` bottleneck and linear output.
The score is the root mean square reconstruction error. A score strictly
above the calibration threshold is marked anomalous.
`--activation linear` fits a principal-component projection with the same
bottleneck width, normalization, calibration and scoring protocol.
With `--activation tanh`, `--decoder-width N` adds a hidden `tanh` layer of
width N to the decoder. This lets the reconstructed sensor vectors follow
curved relationships in the standardized feature space.

`train` uses complete rows carrying `--normal-label` in two disjoint windows.
Each `--exclude-label` removes matching rows from both windows. This supports
overlapping annotations that mark exceptions inside a normal window.
The training window ends at `--train-until`. The calibration window starts
there and ends at `--calibration-until`. `--quantile` selects the empirical
threshold from the calibration scores using the nearest rank, with `0.99` by
default. A quantile of `1` uses the highest calibration score. `--sample-limit`
caps each window's in-memory sample, and `--seed`
controls uniform reservoir sampling and initialization. The versioned JSON
model stores the selected metrics, parameters, training metadata and threshold.
The training summary includes the median reconstruction error in each window.
It also reports the observed alert rate at the chosen calibration threshold.
The training summary records SHA-256 digests of the sampled matrices in row order as
little-endian float64, so repeated runs can verify their inputs.
Separate digests record which observations were sampled using timestamp, boot
and sample key.
Training and scoring summaries report missing or invalid readings per input metric.

`score` defaults to measurements at or after the model's calibration cutoff.
`--eval-label` reports precision, recall and F1 both across the full target
and under `scored_only`. ROC-AUC and average precision use scored rows.
The summary counts incomplete inputs, including how many carry the evaluation label.
It also counts rows whose finite inputs produce a nonfinite reconstruction error.
For scored rows it reports the alert rate and the minimum, mean and maximum
reconstruction error.
Pass `--by-boot` to `score` or `compare` for coverage and alert rates for
each boot. With `--eval-label`, each boot also has its own confusion counts,
precision, recall, F1 and false-positive rate.
`--include-residuals` adds one column per sensor to `--export-scores`. These
columns contain the standardized reading minus its reconstruction.
Use `--negative-label normal` with `--eval-label` to evaluate confirmed
negatives. The report counts rows carrying neither label or both labels
outside the confusion metrics.

`--min-samples N` groups at least N consecutive anomalous measurements per
boot in acquisition order. Normal or unscored measurements and backward clock
steps end an episode. `--max-gap-ms` also splits episodes after a longer gap.
An evaluated episode must contain at least one measurement with a known class.
Episode recall counts annotated windows that contain at least one target
measurement, and matching uses the samples that make up each episode.
The evaluation also reports `episode_gated_samples`, a second set of sample
metrics where a positive prediction must belong to a qualifying episode.

`--event-margin-ms` includes hardware and kernel events near each episode.
`--export-labels FILE` produces boot-scoped candidate annotations for
`aad label import`. Exporting candidates enables grouping with a default of
three measurements per episode. `--label-name` sets the annotation label.
`compare` scores multiple models on one database snapshot. It uses the most
recent calibration cutoff as the default start and reports whether the models
used the same input sensors, values and observation keys. It also checks whether they
scored the same rows within the target, using a fingerprint of the ordered
scoring mask. To compare episode metrics, pass the same grouping options to
`compare`.

Use `--statistical-model` with a baseline saved by `aad detect --save-model`
to include it in the same comparison. Mixed comparisons default to one
measurement per episode and report sample metrics after grouping under
`evaluation.episode_gated_samples` for every model. The saved statistical
profile defines its sensors and any workload or regime conditioning.
Set its score aggregation, direction, smoothing and threshold with the
`--statistical-*` options. By default, the shared test period starts after
the latest recorded fitting or calibration period. Older statistical models
may lack a fitting cutoff. Use `--since` and `--until` to set the shared
test period explicitly.

`calibrate` takes a saved model and writes a new model with the same weights
and an updated threshold. Its calibration window defaults to the previous
cutoff through the new `--calibration-until` value, exclusive. Pass
`--calibration-since` to choose another start at or beyond the end of training.
The new artifact records the calibration window and label scope, the sampled
data fingerprint, and the observed alert rate.
By default, recalibration uses the model's recorded normal label, exclusions
and quantile. Pass `--normal-label`, `--exclude-label` or `--quantile` to
override those settings. `--clear-excluded-labels` clears the recorded list.

See the [README command examples](../README.md#neural-anomaly-detection).

### Campaign summary, HTML report, feature export & maintenance

- **Campaign summary**: `python -m collector.summary --db data/metrics.db [--latest-boot] [--markdown|--json]`
  combines read-only integrity & index checks, completeness, physical bounds,
  label audit and disk growth projections (MiB/day, 14d, 30d).
- **Offline HTML report**: `python -m collector.html_report --db data/metrics.db --output report.html`
  generates a self-contained HTML5 report with inline SVG sparklines, bounds
  violations and optional embedded anomaly episodes (`--baseline-label`).
- **ML feature export**: `python -m collector.features --db data/metrics.db --deltas --rolling 30 --per-boot-zscore --decode-throttle --split-ratios 0.7 0.15 0.15 --output features.csv`
  streams per-boot deltas, rates (`dX/dt`), rolling mean/std, per-boot z-scores
  and decoded NVML throttle flags.
- **Database maintenance**: `python -m collector.backup --verify --json` checks
  SQLite `quick_check`, tables, expected indexes and disk usage;
  `python -m collector.retention --keep-days 30` prunes old data (dry-run by
  default, `--apply` to delete); `python -m collector.merge --output merged.db a.db b.db`
  consolidates multiple databases with schema union and deduplication. All tools
  are also reachable through the unified `python -m collector <command>` CLI.

### Backing up during collection

```bash
python -m collector.backup --db data/metrics.db --output data/metrics-backup.db
python -m collector.backup --db data/metrics.db --output data/metrics-backup.db --timeout 60
```

The backup uses SQLite's online backup API and includes committed transactions
from the active WAL. It never migrates or modifies the source. The destination
must be a new file. A staged copy passes `quick_check` and switches to DELETE
journal mode before publication, producing a self-contained database.
It can be opened by the collector, exporter or report tool.

The copying deadline defaults to 30 seconds and must be finite and positive.
Errors and Ctrl+C remove the partial destination after closing its connection.
Samples or events still queued in the collector's RAM are outside the backup
until they have been committed. Collection can continue throughout the copy.

## 📊 What each reader collects

| Reader          | Columns                                                            | Notes                                                    |
|-----------------|--------------------------------------------------------------------|----------------------------------------------------------|
| `kmsg`          | `kmsg_errors`, `kmsg_criticals`, `kmsg_messages`                  | classified kernel errors, written to `events`            |
| `errcounters`   | `err_mce`, `err_thermal_irq`, `err_aer_*`, `err_ecc_*`…           | hardware counters, no privileges needed                  |
| `k10temp`       | `k10temp_tctl`, `k10temp_tccd1`…                                  | named after `tempN_label`, not after `N`                 |
| `gigabyte_wmi`  | `gigabyte_temp1..6`                                               | unlabelled probes, see the protocol below                |
| `rapl`          | `rapl_pkg_watts`, `rapl_core_watts`                               | derived power, root required                             |
| `nvml`          | `gpu_temp`, `gpu_power_w`, `gpu_throttle_mask`…                   | NVIDIA GPU                                                |
| `amdgpu`        | `amdgpu_edge`, `amdgpu_sclk_mhz`, `amdgpu_busy_pct`…              | AMD GPU/iGPU                                              |
| `nvme`          | `nvme_composite`…                                                 | one reader per disk                                      |
| `psi`           | `psi_cpu_some`, `psi_io_full`…                                    | contention, not utilisation                              |
| `proc`          | `cpu_util`, `cpuN_util`, `load1`, `mem_used_mb`, `cpu_freq_avg`   | derived from jiffies                                     |
| `context`       | `uptime_s`, `top_proc_cpu`, `is_gaming`, `active_window`…         | usage context                                            |

Three of them deserve a word.

<details>
<summary><b>⚡ RAPL — an energy counter, not a power sensor</b></summary>

<br>

**RAPL** is not a power sensor but a cumulative energy counter in µJ. We derive
`P = ΔE / Δt`, and the counter **wraps** at `max_energy_range_uj` (~262 J, i.e.
~4 s at 65 W: it happens constantly). Without handling the wrap, you get negative
power readings every few seconds — and the anomaly detector spends its life
detecting that bug. The symmetric case (counter reset when waking from sleep,
while `CLOCK_MONOTONIC` has not advanced) produces an absurd spike: it is bounded
and replaced by `NULL`. A hole in the data beats an invented spike.

</details>

<details>
<summary><b>📉 PSI — contention, not utilisation</b></summary>

<br>

**PSI** measures **contention**, not utilisation. A CPU at 100 % can have zero
PSI (nobody is waiting); a CPU at 40 % with a PSI of 30 means tasks are blocked.
That is exactly the signal that appears when a system drifts while the classic
metrics stay green.

</details>

<details>
<summary><b>🎮 NVML rather than <code>nvidia-smi</code></b></summary>

<br>

`nvidia-smi` forks a process and takes ~200 ms. At 1 Hz, we would spend 20 % of
the CPU measuring the CPU. NVML is a library call, ~50 µs. `gpu_throttle_mask` is
the most valuable metric there: the hardware itself says *why* it is limiting
itself (thermal, power cap, voltage reliability). That is a free label, stored as
a raw bitmask and decomposed later at feature engineering time.

</details>

## 🧭 Context, or why this is not a Kaggle notebook

Without context, the model learns "hot GPU = anomaly" and alerts as soon as you
start a game. With context, it learns "hot GPU **while nothing is running** =
anomaly".

`is_gaming` is a design decision, not an obvious one. It is **three-valued** here:

| Value   | Meaning                                                                          |
|:-------:|----------------------------------------------------------------------------------|
| `1`     | the active window carries a known hint (`steam_app`, `gamescope`, `lutris`, `wine`…) |
| `0`     | the active window is known and matches no hint                                    |
| `NULL`  | no information (daemon started outside a graphical session, compositor unreachable) |

Writing `0` in the last case would amount to asserting "no game" when we know
nothing. For the same reason, `active_window` and `top_proc_name` are stored as
**raw TEXT**: you cannot re-label data you never collected, whereas the heuristic
can be recomputed at will.

The compositor is queried through the Hyprland IPC socket (not `hyprctl`, which
forks) and at most every 5 seconds.
The optional IPC request has a total 200 ms deadline and a 64 KiB response limit.
Missing sockets and malformed replies leave the window context unknown while
the other context metrics keep working.

`is_compositing` is also a hint: a busy GPU and a known non-game window produce
`1`; an unreachable compositor and a busy GPU produce `NULL`. GPU activity alone
does not prove what is running. `top_proc_cpu` stays `NULL` when no process has a
comparable previous reading, including after PID reuse.

## 🧪 Experimental protocols

### Identifying the 6 `gigabyte_wmi` probes

The driver does not label them. They therefore stay named by index, and the
mapping is determined experimentally — the rename will happen afterwards through
`ALTER TABLE RENAME COLUMN`, which is no reason to guess now.

1. `stress-ng --cpu $(nproc) --timeout 5m` → the probe that rises fastest and
   falls fastest is on the VRM side;
2. GPU load alone → the probe that follows is on the PCIe/chipset side;
3. machine idle, window open → the probe that follows ambient temperature.

> 📝 To be recorded here once it is done.

### Targeted anomaly families

| Label             | How it is provoked                                   |
|-------------------|------------------------------------------------------|
| `fan_curve_low`   | fan curve lowered in the BIOS                        |
| `airflow_blocked` | air intake grille obstructed                         |
| `oc_unstable`     | OC/undervolt out of margin → WHEA in `events`        |
| `stress_ng`       | synthetic reference load                             |
| `gaming`          | real load                                            |
| `normal`          | everything else                                      |

## 🚨 Error detection

This is the `events` table: a point-in-time event — an MCE lasts a microsecond —
cannot exist in a series sampled at 1 Hz. It needs a channel of its own.

"Every possible error" does not exist as a finite list: a driver may invent a
message tomorrow that no pattern knows about. Coverage therefore rests on **three
stages**, each catching the others' blind spots.

### Stage 1 — Classifying kernel messages

38 rules in `collector/errors.py`, arranged into six families: CPU/memory (MCE,
APEI/GHES, ECC, microcode), stability (panic, oops, lockups, RCU stall, GPF),
memory (OOM), GPU (NVIDIA Xid with code translation, AMD resets and faults, video
ECC), storage (NVMe, ATA, block, FS corruption) and bus (PCIe AER, link, USB,
thermal threshold, power, ACPI, firmware, suspend).

The file is **data, not code**: a pattern, a kind, a severity and a sentence of
explanation. Adding a rule does not require touching the engine.

Two sources, chosen at startup:

| Source            | When                          | Deduplication key      |
|-------------------|-------------------------------|------------------------|
| `/dev/kmsg`       | root (default under systemd)  | sequence number        |
| `journalctl -k -f`| without privileges, if systemd| journald cursor        |

Neither forks per tick: `/dev/kmsg` is a descriptor opened once, `journalctl` a
single process for the daemon's whole life.

Malformed journal records are skipped individually: unexpected JSON types,
invalid binary messages, timestamps, priorities and deduplication cursors cannot
disable the kernel reader. A missing timestamp is never replaced by epoch zero.
Live journal reads consume at most 256 KiB and 2,000 physical lines per tick,
including malformed lines. The pending buffer is limited to 8 MiB; overflow
drops old complete lines and logs the loss. Final buffered messages are drained
before an exited journal process is reported as unavailable.
A closed output stream is also unavailable even if its child process is still
running; it cannot masquerade as a healthy source with zero errors forever.

> 🔁 **Startup replays the available buffer of the current boot.** Errors that
> occurred before the collector was launched — at boot, or while the service was
> stopped — are recovered with their original timestamp. The deduplication key
> makes this replay idempotent: restarting three times does not record the same
> MCE three times.

Replay is streamed instead of loading the full journal into memory. It stops
after 50,000 records; the journald replay also has a 30-second deadline. Reaching
either limit is logged, and the replay process is stopped and reaped.

### Stage 2 — The catch-all

Any record the kernel itself marks at priority ≤ 3 (err, crit, alert, emerg) and
that no rule recognises is recorded as `kernel_error` with its raw text. That is
what avoids only detecting the failures you had already imagined.

The trade-off: the kernel emits at "error" priority messages that describe a
normal state (`TDX not supported`, `RAS: Correctable Errors collector
initialized`…). An explicit `BENIGN` list filters them out — without it, every
boot would add the same non-events, and a constant present in 100 % of the rows
teaches a model nothing. It is completed machine by machine, and `--scan` exists
precisely for that.

### Stage 3 — Hardware counters

Independent of the text, and that is what makes them valuable:

- they work **without privileges**, where `/dev/kmsg` requires root;
- they catch what the kernel counts **without necessarily logging it** — a
  corrected PCIe error writes nothing to `dmesg` if the rate limit kicked in, but
  the counter still moves.

| Column                                   | Source                    | What it detects                             |
|------------------------------------------|---------------------------|---------------------------------------------|
| `err_mce`                                | `/proc/interrupts` MCE    | Machine Check counted by the CPU            |
| `err_thermal_irq`                        | `/proc/interrupts` TRM    | thermal threshold crossed ← clogged heatsink |
| `err_threshold_irq`, `err_deferred_irq`  | THR, DFR                  | AMD thresholds and deferred errors          |
| `err_nmi`                                | NMI                       | power supply, RAM, watchdog                 |
| `err_oom_kill`                           | `/proc/vmstat`            | processes killed for lack of memory         |
| `err_ecc_ce`, `err_ecc_ue`               | EDAC                      | corrected / uncorrected memory errors       |
| `err_aer_corr/nonfatal/fatal`            | PCIe AER                  | PCIe link quality                            |
| `err_cpu_throttle`, `err_pkg_throttle`   | `thermal_throttle`        | thermal throttling (Intel)                  |
| `err_gpu_ras`                            | amdgpu RAS               | video memory ECC                            |
| `err_disk_io`                            | `ioerr_cnt`               | SCSI I/O errors                             |
| `err_nvme_state`                         | `/sys/class/nvme/*/state` | controller out of the `live` state          |

Each counter is **both an event and a feature**: its delta per tick becomes a
column of `samples`, and any movement writes a row into `events`. A non-zero value
**at startup** is reported too: a machine already counting 4,000 corrected ECC
errors since boot should say so at the first tick, not wait for the 4,001st.

After a missing read or a counter reset, the delta is `NULL` until a new
baseline is available. An aggregate is unknown if any discovered member is
unreadable, preventing recovery from producing a false error spike. Interrupt
counters share one `/proc/interrupts` snapshot per tick.

For PCIe AER, AAD sums the detailed error indicators and excludes the
`TOTAL_ERR_*` notification counters. The kernel documents that one notification
can contain several indicators; adding both would mix and inflate the counts.
See the [kernel AER ABI](https://www.kernel.org/doc/html/latest/admin-guide/abi-testing.html).

### Coverage, machine by machine

It is not the same everywhere, and `--doctor` says so — including what is **not**
monitored, which matters as much as the rest: without an EDAC controller, a
corrected memory error leaves no trace anywhere.

Measured on the laptop (Ryzen 5 3500U, without root): 9 active counters;
`err_ecc_*` absent (non-ECC memory), `err_cpu_throttle` absent (Intel counter),
`err_gpu_ras` absent (iGPU), `err_disk_io` absent (NVMe, not SCSI).
On the desktop, expect the GPU RAS counters to appear and, depending on the
motherboard, EDAC.

## ⚠️ Known limitations

Saying them beats pretending.

- **CPU frequency.** `cpuinfo_avg_freq` (amd-pstate, recent kernels) is a
  measurement; `scaling_cur_freq`, used as a fallback, is only a governor setpoint
  and lies outright on AMD P-State. The true effective frequency would require
  reading the APERF/MPERF MSRs — out of scope.
- **PSI.** We store `avg10`, already smoothed by the kernel. The `total` counter
  (cumulative, in µs) would be derivable and more precise; it can still be picked
  up later if the 14-day horizon calls for it.
- **`top_proc_cpu`** is a percentage of **one** core: 400 % is possible for a
  multithreaded process. Scanning `/proc` costs a few milliseconds per tick over
  ~500 processes.
- **Wall-clock corrections.** Every reading is retained, even when timestamps
  repeat or move backwards. `sample_id` preserves insertion order; correlations
  with experiment windows still depend on the accuracy of the wall clock.
- **`is_gaming`** rests on a deliberately short list of hints. Each entry is a
  hypothesis about the dataset; that is why the raw value is kept alongside.
- **iGPU.** `amdgpu_busy_pct` on an iGPU measures a chip that shares its thermal
  budget and its memory with the CPU: correlations there do not have the same
  meaning as on a discrete card.
- **kmsg error timestamps.** `/dev/kmsg` records are dated in µs since boot on a
  clock that does not count suspended time: after a sleep, an earlier event can be
  dated a few minutes ahead.  The journald backend, by contrast, gives an exact
  absolute timestamp.
- **Errors while the collector is stopped.** The replay covers the buffer of the
  **current boot** only. An error from a previous boot is not recovered —
  `journalctl -k -b -1` still has to be done by hand.
- **The `BENIGN` list is empirical.** It was built from the messages actually
  observed; a driver present only on the other machine can introduce a new false
  positive. That is what `--scan` is for before launching a 14-day collection.

## 📦 Dependencies

None required: `/proc`, `/sys` and the standard library (`sqlite3` included) are
enough. `nvidia-ml-py` is optional and only matters on NVIDIA machines — without
it, `NvmlReader` disables itself cleanly at startup.
The optional `ml` extra installs NumPy for neural training and scoring.
