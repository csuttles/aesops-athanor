# Aesop's Athanor

A word furnace that distills raw language into phonetic and semantic gold.

![Aesop's Athanor](data/images/Aesops-Athanor.png)

**Phonetic, Metrical, & Associative Rhyme Forge**

Aesop's Athanor is a lexical distillation engine, FastAPI service, and interactive web workbench built for lyricists, poets, and writers. It indexes words across three dimensions—**ARPAbet phonetics & stress meter**, **consonant articulation texture** (percussive, sibilant, flow), and **2-hop associative semantic graphs**—allowing you to run compound queries that intersect sound, rhythm, and meaning.

---

## Features

- **Compound Query DSL**: Combine semantic tags (`#occult`), articulatory textures (`@plosive`), metrical stress masks (`10`, `*10*`), phonetic rhymes (`~candle`), shell wildcards (`can*`), and exclusions (`-candor`) in a single query string.
- **Phonetic & Metrical Analysis**: Powered by CMU Pronouncing Dictionary (`cmudict`) with automatic grapheme-to-phoneme (`g2p-en`) fallback for out-of-vocabulary words. Extracts vowel skeletons, rhyme tails, syllable counts, stress patterns, and metrical feet (`trochee`, `iamb`, `dactyl`, `anapest`, `spondee`).
- **Articulatory Texture Scoring**: Quantifies every word across `percussive_score`, `sibilance_score`, and `flow_score` (0.0–1.0) and classifies its `dominant_texture` (`plosive`, `fricative`, `affricate`, `nasal`, `liquid`, `glide`).
- **2-Hop Associative Semantic Expansion**: Builds a weighted semantic neighborhood from WordNet (synsets, definitions, hyponyms, holonyms, antonyms, topic domains) and optional ConceptNet 5 assertions, performing 2-hop lateral expansion to surface thematic clusters.
- **Dynamic Clustering**: Group search results on the fly by `vowel_skeleton`, `rhyme_tail`, `dominant_texture`, `meter_foot`, or flat (`none`).
- **Interactive Forge UI**: Includes a persistent **Rhyme Bank**, a **Verse Scratchpad** saved to `localStorage`, live custom association tagging, and keyboard shortcuts (`/` or `Cmd/Ctrl+K` to focus search, `Esc` to blur).

---

## Architecture & Project Layout

```text
aesops-athanor/
├── frontend/
│   ├── index.html               # Interactive Rhyme Forge UI
│   └── app.js                   # Client state, API queries, and localStorage persistence
├── src/aesops_athanor/
│   ├── main.py                  # FastAPI application factory & REST endpoints
│   ├── controllers/
│   │   └── lexeme_controller.py # Query parsing, repository orchestration, and clustering
│   ├── models/
│   │   ├── phonetic_engine.py   # ARPAbet parsing, stress masks, meter & texture scoring
│   │   ├── query_spec.py        # SearchCriteria, GroupByMode, and WebQueryParser
│   │   └── word_entry.py        # Pydantic domain models for lexemes
│   ├── repositories/
│   │   ├── base.py              # Abstract WordRepository interface
│   │   └── mongo_repo.py        # MongoDB query builder and persistence layer
│   └── etl/
│       ├── extractors.py        # CMUdict, WordNet, and ConceptNet 5 extractors
│       ├── transformers.py      # 2-hop graph expander and LexemeTransformer
│       ├── loaders.py           # MongoDB bulk upserter and NDJSON.gz checkpointer
│       └── pipeline.py          # `athanor-etl` CLI entrypoint
└── tests/
    ├── integration/
    │   └── test_api.py          # End-to-end FastAPI endpoint tests
    └── unit/
        ├── test_app_and_repo.py # Controller and MongoDB filter tests
        ├── test_etl_pipeline.py # Extractor, transformer, and CLI tests
        └── test_query_spec.py   # Compound query parser tests
```

---

## Prerequisites & Installation

- **Python**: 3.11+
- **MongoDB**: Running locally on `mongodb://localhost:27017` (or provide a custom `--mongo-uri`)
- **Poetry**: Dependency management

Install dependencies:

```bash
poetry install
```

---

## ETL Pipeline & Database Seeding

Use the `athanor-etl` CLI to distill lexemes, expand 2-hop semantic graphs, write compressed NDJSON checkpoints, and populate MongoDB.

### 1. Full Seed (CMUdict + WordNet 2-Hop Graph)

```bash
poetry run athanor-etl seed
```

Optional flags:
- `--limit 5000`: Cap the number of extracted words for fast local development seeding.
- `--conceptnet-csv path/to/assertions.csv.gz`: Merge ConceptNet 5 English edges into the 2-hop associative graph.
- `--mongo-uri mongodb://localhost:27017`: Target MongoDB URI.
- `--db-name aesops_athanor`: Target MongoDB database name.
- `--checkpoint-path data/staging/athanor_seed.ndjson.gz`: Output path for the compressed NDJSON checkpoint.

### 2. Ingest Custom Vocabulary

Add domain-specific, archaic, or invented words (using `g2p-en` fallback for pronunciation and WordNet for associations):

```bash
poetry run athanor-etl enrich-words custom_words.txt
```

### 3. Restore from Checkpoint

Reload a pre-distilled `.ndjson.gz` checkpoint directly into MongoDB without re-running extraction:

```bash
poetry run athanor-etl restore-checkpoint data/staging/athanor_seed.ndjson.gz
```

---

## Running the Server & Workbench

Start the FastAPI application and static frontend with Uvicorn:

```bash
poetry run uvicorn aesops_athanor.main:app --reload
```

Open `http://127.0.0.1:8000` in your browser to use the **Aesop's Athanor** web interface, or visit `http://127.0.0` for interactive Swagger API documentation.

---

## Query Language & Usage Examples

The search bar and `q` query parameter support compound operators that can be combined in any order:

| Operator | Syntax | Description | Example |
| :--- | :--- | :--- | :--- |
| **Semantic Tag** | `#<tag>` | Match direct or 2-hop lateral semantic associations | `#occult`, `#fire` |
| **Articulation Texture** | `@<texture>` | Filter by dominant articulatory class (`@plosive`, `@fricative`, `@sibilant`, `@affricate`, `@nasal`, `@liquid`, `@flow`, `@glide`) | `@plosive`, `@sibilant` |
| **Rhyme Target** | `~<word>` | Match words sharing the target's phonetic rhyme tail (excluding the target word itself) | `~candle` |
| **Stress Mask** | `[012*?]+` | Match syllable stress patterns (`1` = primary, `2` = secondary, `0` = unstressed, `*` = wildcard, `?` = single syllable) | `10`, `*10*`, `1?0` |
| **Text Wildcard** | `<pattern>` | Match word spelling with `*` and `?` wildcards | `can*`, `s?rp*` |
| **Exclusion** | `-<term>` | Exclude specific words from results | `-candor` |

### Compound Query Examples

- **Trochaic rhymes for "candle" with occult associations:**
  ```text
  ~candle #occult 10
  ```
- **Percussive/plosive words linked to fire, excluding "ember":**
  ```text
  #fire @plosive -ember
  ```
- **Three-syllable dactyls (`100`) starting with `s` that evoke shadow:**
  ```text
  s* 100 #shadow
  ```
- **Sibilant words sharing assonance with "venom":**
  Combine `q=@sibilant #venom` with query parameter `assonance_with=venom`.

---

## REST API Examples

### 1. Compound Search (`GET /api/v1/search`)

```bash
curl -G "http://127.0.0" \
  --data-urlencode "q=~candle #occult" \
  --data-urlencode "group_by=vowel_skeleton" \
  --data-urlencode "min_percussive=0.3"
```

### 2. Inspect a Single Lexeme (`GET /api/v1/lexemes/{word}`)

```bash
curl "http://127.0.0"
```

### 3. Attach a Custom Lateral Association (`POST /api/v1/lexemes/{word}/associations`)

```bash
curl -X POST "http://127.0.0" \
  -H "Content-Type: application/json" \
  -d '{"tag": "tallow", "weight": 0.9}'
```

---

## Development & Testing

Run the linter and full pytest suite with coverage:

```bash
poetry run ruff check .
poetry run pytest --cov=aesops_athanor
```

