import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import click
import sys
from datetime import datetime, timedelta
from src.db import DBManager
from src.client import fetch_models_iterator
from rich.console import Console
from rich.table import Table

console = Console()
db = DBManager()

@click.command(context_settings=dict(help_option_names=['-h', '--help']))
# Sync options
@click.option('--update', '-u', is_flag=True, help='Update the local cache from Hugging Face')
@click.option('--limit', '-l', default=None, type=int, help='Limit update count (for testing)')

# Filter options
@click.option('--author', '-a', help='Filter by author')
@click.option('--name-regex', '-n', help='Filter ID by regex')
@click.option('--type', '-t', 'pipeline', help='Filter by pipeline tag (e.g. text-generation)')
@click.option('--quantization', '-q', help='Filter by quantization (e.g. Q4_K_M)')
@click.option('--min-size', type=int, help='Min size in bytes')
@click.option('--max-size', type=int, help='Max size in bytes')
@click.option('--min-date', '-d', help='Filter by last modified date (YYYY-MM-DD)')
@click.option('--view-limit', '-v', default=20, help='Number of rows to show')
def main(update, limit, author, name_regex, pipeline, quantization, min_size, max_size, min_date, view_limit):
    """
    HF Models CLI Wrapper.
    Manages local cache of HF models and provides filtering.
    """
    
    # 1. Cache Check
    last_sync = db.get_last_sync_time()
    now = datetime.now()
    
    if last_sync:
        age = now - last_sync
        if age > timedelta(days=7):
            console.print(f"[bold yellow]WARNING: Cache is {age.days} days old. It could be outdated. Refresh with --update.[/]")
    else:
        if not update:
             console.print("[bold yellow]WARNING: No local cache found. Please run with --update to fetch models.[/]")

    # 2. Update if requested
    if update:
        # Guardrail: If filters are present and limit is NOT set, default to 100
        # Filters that affect server-side fetch: author, name_regex, type (pipeline)
        filters_active = any([author, name_regex, pipeline])
        if filters_active and limit is None:
             console.print("[bold yellow]Guardrail Active: Targeted update limiting to first 100 results.[/]")
             limit = 100

        console.log("[bold box]Starting Update...[/]")
        total = 0
        try:
            # Pass filters to fetch logic to support targeted updates
            # 'name_regex' works as 'search' for HF API (fuzzy match)
            # 'quantization' is client-side, so we still fetch all files for a model, 
            # but if user filters by quant, we can't easily filter ON SERVER unless searching for "GGUF" etc.
            # But the requirement is "update them if there are any changes".
            # Mapping:
            # author -> author
            # name_regex -> search
            # type -> pipeline
            
            for batch in fetch_models_iterator(limit=limit, author=author, search=name_regex, pipeline=pipeline):
                db.upsert_models(batch)
                total += len(batch)
                console.log(f"Synced {total} records...")
            
            db.update_last_sync_time()
            console.log(f"[bold green]Update complete. Total records: {total}[/]")
        except Exception as e:
            console.print(f"[bold red]Error during update: {e}[/]")

    # 3. List/Filter
    # Build filter dict
    filters = {
        'author': author,
        'name_regex': name_regex,
        'pipeline': pipeline,
        'quantization': quantization,
        'min_size': min_size,
        'max_size': max_size,
        'start_date': min_date
    }
    
    # Only list if we are not just updating (or if user wants to see results after update)
    # The requirement says: "if update argument is nor passed use the filter arguments to printt he list of models."
    # It implies if update IS passed, maybe optionally don't print? 
    # But usually nice to see. Let's print if filters are present OR if update is not present.
    # Actually simpler: Always print list based on filters/defaults.
    
    models = db.get_models(filters, limit=view_limit)
    
    if not models:
        console.print("[yellow]No models found matching criteria.[/]")
        return

    # Display Models Table FIRST
    table = Table(title="Models")
    table.add_column("ID", style="cyan")
    table.add_column("Quant", style="magenta")
    table.add_column("Downloads", style="green")
    table.add_column("Type", style="blue")
    table.add_column("Size", style="dim")
    
    for m in models:
        # Schema: id, author, lastModified, downloads, likes, pipeline_tag, private, size, quantization
        # Indices: 0, 1,      2,            3,         4,     5,            6,       7,    8
        m_id = m[0]
        m_quant = m[8]
        m_dl = str(m[3])
        m_type = str(m[5])
        
        m_size_val = m[7]
        m_size = "N/A"
        if m_size_val:
            # Show in GB
            gb_val = m_size_val / (1024**3)
            if gb_val < 1.0:
                 mb_val = m_size_val / (1024**2)
                 m_size = f"{mb_val:.1f} MB"
            else:
                 m_size = f"{gb_val:.2f} GB"
        
        table.add_row(m_id, m_quant, m_dl, m_type, m_size)
    
    console.print(table)

    # Hydration Step: Check for missing sizes/metadata in displayed models AFTER display
    models_to_hydrate = []
    for i, m in enumerate(models):
        # schema index 7 is size.
        # Check if size is missing OR if pipeline is None (since we fixed pipeline fetch)
        if m[7] is None or m[7] == 0:
            models_to_hydrate.append((i, m[0], m[8])) # index, id, quantization

    if models_to_hydrate:
        # We assume one fetch gets all quant sizes for a model ID.
        unique_ids = set(x[1] for x in models_to_hydrate)
        
        from src.client import fetch_model_details 
        
        updates_count = 0
        with console.status(f"[bold dim]Hydrating details for {len(unique_ids)} models... (background update)[/]") as status:
            for uid in unique_ids:
                details = fetch_model_details(uid)
                if details:
                    db.update_model_sizes(uid, details)
                    updates_count += 1
        
        if updates_count > 0:
            console.print(f"[bold green]Updated details for {updates_count} models. Run command again to see changes.[/]")

if __name__ == '__main__':
    main()
