# Hugging Face DuckDB CLI Tool

A CLI tool that uses **DuckDB** for high-performance storage and **Hugging Face Hub** for fetching model data.

## Features
1.  **Sync**: Fetches models from Hugging Face and upserts them into DuckDB.
2.  **List**: Queries the local DuckDB instance with filters.
3.  **Benchmark**: Demonstrates storing, updating, and deleting millions of records efficiently.

## Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Wrapper (Recommended)
The `wrapper.py` script manages the cache and provides advanced filtering.

**Update Cache (Smart Sync):**
```bash
# Update everything
python wrapper.py -u -l 1000

# Targeted Update (only update models matching filters)
python wrapper.py -u -a "google"
```

**List Models (with Filters):**
```bash
# Filter by Author
python wrapper.py -a "google"

# Filter by Regex
python wrapper.py -n "^google/.*"

# Filter by Quantization
python wrapper.py -q "Q4_K_M"

# Filter by Size
python wrapper.py --min-size 1000000000 --max-size 5000000000
```

> [!NOTE]
> **Incremental Size Fetching**: File sizes are automatically fetched and cached when viewing models. They are displayed in **GB** (or MB for small files). 

**Check Cache Status:**
Running without update will warn if cache is > 7 days old.
```bash
python wrapper.py
```

### 3. Benchmark
To verify performance:
```bash
python -m src.cli benchmark --count 100000
```

## Implementation Details
-   `src/db.py`: Handles DuckDB connection. Uses `INSERT OR REPLACE` for upserts and `USING SAMPLE` for efficient random updates/deletes in benchmarks.
-   `src/client.py`: Uses `huggingface_hub`'s `list_models` iterator.
-   `src/cli.py`: Uses `click` and `rich` for the interface.
