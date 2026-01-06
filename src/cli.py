import click
from rich.console import Console
from rich.table import Table
from src.db import DBManager
from src.client import fetch_models_iterator

console = Console()
db = DBManager()

@click.group()
def cli():
    pass

@cli.command()
@click.option('--limit', default=None, type=int, help='Limit number of models to fetch from Hub')
def sync(limit):
    """Update model list from Hugging Face."""
    console.log("Starting sync from Hugging Face...")
    total = 0
    for batch in fetch_models_iterator(limit=limit):
        db.upsert_models(batch)
        total += len(batch)
        console.log(f"Synced {total} models so far...")
    console.log(f"[bold green]Sync complete. Total models: {total}[/]")

@cli.command()
@click.option('--author', help='Filter by author')
@click.option('--pipeline', help='Filter by pipeline tag')
@click.option('--limit', default=20, help='Number of rows to show')
def list(author, pipeline, limit):
    """List models with filters."""
    filters = {}
    if author:
        filters['author'] = author
    if pipeline:
        filters['pipeline_tag'] = pipeline
        
    models = db.get_models(filters, limit=limit)
    
    table = Table(title="Models")
    table.add_column("ID", style="cyan")
    table.add_column("Author", style="magenta")
    table.add_column("Downloads", style="green")
    table.add_column("Likes", style="yellow")
    table.add_column("Task", style="blue")
    
    for m in models:
        # m is a tuple: id, author, lastModified, downloads, likes, pipeline_tag, private
        table.add_row(m[0], str(m[1]), str(m[3]), str(m[4]), str(m[5]))
        
    console.print(table)

@cli.command()
@click.option('--count', default=1_000_000, help='Number of records')
def benchmark(count):
    """Run benchmark (Store, Update, Delete) with millions of records."""
    console.log(f"Starting benchmark with {count} records...")
    
    # 1. Store
    db.benchmark_bulk_insert(count)
    
    # 2. Update (update 10% or just run update query on all?)
    # Request says "updates some of them". Let's update 10%.
    update_count = int(count * 0.1)
    db.benchmark_bulk_update(update_count)
    
    # 3. Delete (delete some of them)
    delete_count = int(count * 0.1)
    db.benchmark_bulk_delete(delete_count)
    
    total_count = db.count_models()
    console.log(f"[bold green]Benchmark complete. Final DB count: {total_count}[/]")

if __name__ == '__main__':
    cli()
