import duckdb
import pandas as pd
import random
import string
import time
from datetime import datetime
from rich.console import Console

console = Console()

class DBManager:
    def __init__(self, db_path="models.duckdb"):
        self.con = duckdb.connect(db_path)
        self.init_db()

    def init_db(self):
        # Models table with composite key (id, quantization)
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS models (
                id VARCHAR,
                author VARCHAR,
                lastModified VARCHAR,
                downloads INTEGER,
                likes INTEGER,
                pipeline_tag VARCHAR,
                private BOOLEAN,
                size BIGINT,
                quantization VARCHAR,
                PRIMARY KEY (id, quantization)
            )
        """)
        
        # Metadata table for sync tracking
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                key VARCHAR PRIMARY KEY,
                value VARCHAR
            )
        """)
        
        # Initialize last_sync if not present
        result = self.con.execute("SELECT value FROM metadata WHERE key='last_sync'").fetchone()
        if not result:
            self.con.execute("INSERT INTO metadata VALUES ('last_sync', NULL)")

    def get_last_sync_time(self):
        val = self.con.execute("SELECT value FROM metadata WHERE key='last_sync'").fetchone()[0]
        if val:
            return datetime.fromisoformat(val)
        return None

    def update_last_sync_time(self):
        now_str = datetime.now().isoformat()
        self.con.execute("UPDATE metadata SET value = ? WHERE key='last_sync'", [now_str])

    def upsert_models(self, models_data):
        if not models_data:
            return

        self.con.execute("CREATE TEMP TABLE IF NOT EXISTS temp_models AS SELECT * FROM models WHERE 1=0")
        
        df = pd.DataFrame(models_data)
        
        expected_cols = ['id', 'author', 'lastModified', 'downloads', 'likes', 'pipeline_tag', 'private', 'size', 'quantization']
        for col in expected_cols:
            if col not in df.columns:
                df[col] = None
        
        df = df[expected_cols]
        
        self.con.register('df_view', df)
        self.con.execute("INSERT INTO temp_models SELECT * FROM df_view")
        self.con.unregister('df_view')

        # Upsert with composite key
        self.con.execute("""
            INSERT OR REPLACE INTO models SELECT * FROM temp_models
        """)
        
        self.con.execute("DROP TABLE temp_models")
        # console.log(f"Upserted {len(models_data)} records.")

    def get_models(self, filters=None, limit=50):
        query = "SELECT * FROM models"
        conditions = []
        params = []
        
        if filters:
            for k, v in filters.items():
                if v is None:
                    continue
                    
                if k == 'author': # Exact match for simplicity, or could be LIKE
                    conditions.append("author = ?")
                    params.append(v)
                elif k == 'pipeline':
                    conditions.append("pipeline_tag = ?")
                    params.append(v)
                elif k == 'name_regex':
                    conditions.append("regexp_matches(id, ?)")
                    params.append(v)
                elif k == 'min_size':
                    conditions.append("size >= ?")
                    params.append(v)
                elif k == 'max_size':
                    conditions.append("size <= ?")
                    params.append(v)
                elif k == 'start_date': # ISO/String comparison works for YYYY-MM-DD
                    conditions.append("lastModified >= ?")
                    params.append(v)
                elif k == 'quantization':
                    conditions.append("quantization = ?")
                    params.append(v)
        
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        
        # Determine sorting? Maybe default by downloads desc
        query += " ORDER BY downloads DESC"
        
        if limit:
            query += f" LIMIT {limit}"
        
        return self.con.execute(query, params).fetchall()

    def count_models(self):
        return self.con.execute("SELECT COUNT(*) FROM models").fetchone()[0]

    # Implement Benchmarks compatible with new schema
    def benchmark_bulk_insert(self, num_records):
        console.rule(f"[bold red]Benchmark: Bulk Insert {num_records} records[/]")
        start_time = time.time()
        
        batch_size = 500_000 # Reduced batch size for safety with more columns
        remaining = num_records
        
        while remaining > 0:
            current_batch = min(remaining, batch_size)
            self.con.execute(f"""
                INSERT OR IGNORE INTO models
                SELECT 
                    uuid()::VARCHAR as id,
                    'author_' || (random() * 1000)::INT as author,
                    '2023-01-01' as lastModified,
                    (random() * 1000000)::INT as downloads,
                    (random() * 10000)::INT as likes,
                    CASE WHEN random() > 0.5 THEN 'text-generation' ELSE 'image-classification' END as pipeline_tag,
                    false as private,
                    (random() * 10000000000)::BIGINT as size,
                    'Source' as quantization
                FROM generate_series({current_batch})
            """)
            remaining -= current_batch
            console.log(f"Inserted batch of {current_batch}...")

        duration = time.time() - start_time
        console.log(f"Inserted {num_records} records in {duration:.2f} seconds.")

    def benchmark_bulk_update(self, num_records):
        console.rule(f"[bold red]Benchmark: Update {num_records} records[/]")
        start_time = time.time()
        # Update logic: update distinct IDs.
        # Since we have composite PK, we update based on ID for simplicity of benchmark
        self.con.execute(f"""
            UPDATE models 
            SET downloads = downloads + 1 
            WHERE id IN (SELECT id FROM models USING SAMPLE {num_records} ROWS)
        """)
        duration = time.time() - start_time
        console.log(f"Updated {num_records} records in {duration:.2f} seconds.")

    def update_model_sizes(self, model_id, size_map):
        """
        Update sizes and potentially precision for a specific model ID.
        size_map: {quantization: size, 'DefaultPrecision': 'F16', ...}
        """
        # Handle Precision update first
        if 'DefaultPrecision' in size_map:
            precision = size_map.pop('DefaultPrecision')
            # Try to update 'Source' to the actual precision
            # If 'Source' row exists, update its quantization value.
            # But changing PK is tricky. 
            # Strategy: Insert new record with precision, delete source?
            # Or just update if no conflict.
            try:
                self.con.execute("""
                    UPDATE models 
                    SET quantization = ? 
                    WHERE id = ? AND quantization = 'Source'
                """, [precision, model_id])
            except Exception:
                # Conflict or error, ignore
                pass
                
            # If the row was 'Source' and now is 'F16', subsequent updates for 'Source' 
            # in this loop (if any) would fail or need mapping.
            # But 'Source' key in size_map corresponds to the unquantized size.
            # So we should map 'Source' key to 'F16' (precision) for the size update below.
            if 'Source' in size_map:
                size_map[precision] = size_map.pop('Source')

        # Handle Pipeline Tag update
        if 'pipeline_tag' in size_map:
            p_tag = size_map.pop('pipeline_tag')
            try:
                self.con.execute("""
                    UPDATE models 
                    SET pipeline_tag = ? 
                    WHERE id = ?
                """, [p_tag, model_id])
            except Exception:
                pass

        for quant, size in size_map.items():
            self.con.execute("""
                UPDATE models 
                SET size = ? 
                WHERE id = ? AND quantization = ?
            """, [size, model_id, quant])
    
    def benchmark_bulk_delete(self, num_records):
        console.rule(f"[bold red]Benchmark: Delete {num_records} records[/]")
        start_time = time.time()
        self.con.execute(f"""
            DELETE FROM models 
            WHERE id IN (SELECT id FROM models USING SAMPLE {num_records} ROWS)
        """)
        duration = time.time() - start_time
        console.log(f"Deleted {num_records} records in {duration:.2f} seconds.")
