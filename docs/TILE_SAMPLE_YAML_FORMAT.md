# Tile sample spec yaml file format

A tile sample spec file tells the detector which images make up one capture of one tile, so that the
sample can be queued for processing. Import it on the **Sample** page, in the block
**Import Tile Sample From Spec Yaml File**.

Samples captured by the CGRAS coordinator are sent to the detector automatically, so spec files are only
needed to import images from elsewhere (other cameras, re-imports, archived captures). The file can be
written by hand or by a script.

The coordinator writes a spec file for every tile sample it captures:
`tile_sample_spec_<tile_id>_<batch_id>.yaml`, in the tile sample folder beside `index.html` and
`log_records.txt`. To re-import captured samples into the detector, select the season folder of the
coordinator's images in the folder search of the import block. For older samples, run
`cgras_coordinator/scripts/generate_tile_sample_spec_files.py --apply` to create any missing spec files.

An example file is in `cgras_detector/docs/tile_samples/tile_sample_spec_example.yaml` and can be
downloaded from the import block.

## Recognising a spec file

- The file name ends in `.yaml` or `.yml`.
- The top level of the file (keys not indented) has `tile_id:`, `batch_id:` and `images:`.

The folder search of the import block uses these two rules. Other yaml files, such as the per-image
metadata files (`..._<x>_<y>.yaml`) and `Tile_*.yaml` files written by the coordinator, or the detector's
own `params.yaml`, are not spec files and are skipped.

## Fields

### Required

| Field | Type | Example | Meaning |
|---|---|---|---|
| `tile_id` | text | `2026Nov-999000000000088` | `<season>-<tile RFID>` |
| `batch_id` | text | `CG1-261113090908` | Capture session id, usually `<station>-<yymmddHHMMSS>` |
| `batch_time` | date time | `'2026-11-13 09:09:08'` | Start of the capture session, `YYYY-MM-DD HH:MM:SS` |
| `season` | text | `2026Nov` | Spawning season. Letters, digits and `_` only |
| `species` | text | `acropora kenti` | Species name: letters and single spaces. Stored in lower case |
| `settle_time` | date | `'2026-11-08'` | Settlement date, `YYYY-MM-DD`. The age of the sample is `batch_time - settle_time` in days |
| `tile_size` | `[w, h]` | `[280, 280]` | Tile size in mm |
| `frame_size` | `[w, h]` | `[295, 295]` | Frame size in mm |
| `images` | list | see below | One entry per image of the capture grid |

### Optional

| Field | Type | Default | Meaning |
|---|---|---|---|
| `species_code` | text | the code the detector already uses for the species | Short code used in folder names, e.g. `Aken`. 2 to 12 letters or digits |
| `num_tabs` | `[cols, rows]` | detector configuration | Number of tabs on the tile |
| `spawn_time` | date | none | Spawning date, `YYYY-MM-DD` |
| `image_files_parent_folder` | path | none | Folder that the image `file` paths are relative to. Without it, each `file` must be an absolute path |
| `importer_id` | text | `Unknown` | Who or what created the file |
| `operator` | text | `Unknown` | Person responsible |
| `remarks` | text | empty | Free text, shown in the confirm dialog |

Keys that are not listed are ignored.

### Image entries

| Field | Required | Meaning |
|---|---|---|
| `x` | yes | Column of the image in the capture grid, starting at 0 |
| `y` | yes | Row of the image in the capture grid, starting at 0 |
| `file` | yes | Image file name, relative to `image_files_parent_folder`, or an absolute path |
| `metadata` | no | Any key/values, stored with the image |
| `capture_id` | no | Unique id of the image. Default `<tile_id>_<batch_id>-<x>-<y>` |

## Rules checked on import

- All required fields are present, and `num_tabs` (if given) is two positive numbers.
- The grid is complete: every `(x, y)` from `(0, 0)` to `(max x, max y)` has an image.
  CGRAS robot captures are 4 x 6 (x = 0..3, y = 0..5).
- Every image file exists **on the detector computer**. Paths are read by the detector, not by the
  browser. If a path contains an `Export` folder, the detector uses the matching image in `Original`
  when it exists, and falls back to `Export` otherwise.
- The tile sample (`<tile_id>_<batch_id>`) has not been imported before.
- `batch_time` and `settle_time` are valid dates.

## Where the output goes

The detector writes its results to
`detector/data/<season>/<species_code>/<season>-<species_code>-<RFID>_<batch_id>/`, where `<RFID>` is
`tile_id` without the leading `<season>-`. If `tile_id` does not start with `<season>-`, or the season
contains characters other than letters, digits and `_`, the output goes to
`detector/data/<season>/<tile_id>_<batch_id>/` instead.

## Minimal example

```yaml
tile_id: 2026Nov-999000000000088
batch_id: CG1-261113090908
batch_time: '2026-11-13 09:09:08'
season: 2026Nov
species: acropora kenti
settle_time: '2026-11-08'
tile_size: [280, 280]
frame_size: [295, 295]
image_files_parent_folder: /path/to/2026Nov-Aken-999000000000088_CG1-261113090908/Export
images:
  - {x: 0, y: 0, file: 2026Nov-999000000000088_CG1-261113090908_0_0.jpg}
  - {x: 1, y: 0, file: 2026Nov-999000000000088_CG1-261113090908_1_0.jpg}
  - {x: 0, y: 1, file: 2026Nov-999000000000088_CG1-261113090908_0_1.jpg}
  - {x: 1, y: 1, file: 2026Nov-999000000000088_CG1-261113090908_1_1.jpg}
```

Quote dates and date times (`'2026-11-08'`) so that they are read as text exactly as written.
