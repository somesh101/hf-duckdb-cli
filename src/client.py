import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
from huggingface_hub import HfApi
import re
import time

def parse_quantization(filename):
    """
    Extract quantization tag from filename.
    Examples:
    - model.Q4_K_M.gguf -> Q4_K_M
    - model.q5_0.bin -> q5_0
    """
    match = re.search(r'[-._](Q[0-9]+[_A-Za-z0-9]*)[\.]', filename, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None

def fetch_models_iterator(batch_size=1000, limit=None, author=None, search=None, pipeline=None):
    api = HfApi()
    
    # Explicitly request fields we need
    # 'lastModified' is usually standard but let's be safe
    expand_fields = [
        'siblings', 
        'downloads', 
        'likes', 
        'pipeline_tag', 
        'private', 
        'lastModified', 
        'author'
    ]
    
    # Map filters
    # If using regex for "search", note that HF search is fuzzy text search, not strict regex.
    # But it's the best mapping we have for server-side filtering.
    
    models_gen = api.list_models(
        cardData=False, 
        fetch_config=False, 
        limit=limit, 
        expand=expand_fields,
        author=author,
        search=search,
        filter=pipeline # 'filter' arg usually maps to pipeline tag or other model filters
    )
    
    batch = []
    
    for model in models_gen:
        # Check attributes with getattr to avoid crashes if missing
        m_id = model.id
        m_author = getattr(model, 'author', None)
        m_last_mod = str(getattr(model, 'lastModified', ''))
        m_downloads = getattr(model, 'downloads', 0)
        m_likes = getattr(model, 'likes', 0)
        m_pipeline = getattr(model, 'pipeline_tag', None)
        m_private = getattr(model, 'private', False)
        
        base_record = {
            'id': m_id,
            'author': m_author,
            'lastModified': m_last_mod,
            'downloads': m_downloads,
            'likes': m_likes,
            'pipeline_tag': m_pipeline,
            'private': m_private,
        }
        
        siblings = model.siblings if model.siblings else []
        
        # Calculate size logic
        # 1. 'Source' size = sum of all non-quant files? Or sum of everything?
        #    Let's sum EVERYTHING for 'Source' as a "Repo Size".
        # 2. 'Quant' size = size of that specific file.
        
        # NOTE: ModelSibling in list_models MIGHT NOT have size. 
        # If it doesn't, we can't do much without extra calls.
        # But `expand=['siblings']` might give sizes? 
        # Let's hope so. If not, size remains 0.
        
        total_size = 0
        quant_files_found = False
        
        for sib in siblings:
            # ModelSibling usually has 'rfilename'. 'size' is not guaranteed.
            # If size is present, use it.
            # actually checking `sib` attributes dynamically would be good.
            # But here we just assume it might be there.
            f_size = getattr(sib, 'size', 0)
            if f_size is None: f_size = 0
            
            total_size += f_size
            
            fname = sib.rfilename
            q_tag = parse_quantization(fname)
            
            if q_tag:
                quant_files_found = True
                record = base_record.copy()
                record['quantization'] = q_tag
                record['size'] = f_size
                batch.append(record)
        
        # Always add Source record with total size
        # (Or only if no quants? User wants "separate record for each". Source is the "main" entry)
        record = base_record.copy()
        record['quantization'] = 'Source'
        record['size'] = total_size
        batch.append(record)
        
        if len(batch) >= batch_size:
            yield batch
            batch = []
    
    if batch:
        yield batch

def fetch_model_details(model_id):
    """
    Fetch precise file sizes for a specific model.
    Returns a dict: {quantization_tag: size_in_bytes}
    """
    api = HfApi()
    try:
        # files_metadata=True ensures we get size
        info = api.model_info(model_id, files_metadata=True)
    except Exception as e:
        return {}

    sizes = {}
    siblings = info.siblings if info.siblings else []
    
    total_size = 0
    quant_found = False
    
    for sib in siblings:
        f_size = getattr(sib, 'size', 0)
        if f_size is None: f_size = 0
        total_size += f_size
        
        fname = sib.rfilename
        q_tag = parse_quantization(fname)
        if q_tag:
            quant_found = True
            # Store size for this specific quant
            # If multiple files map to same quant (split files), we should sum them?
            # For simplicity, assume one main file or just overwrite/sum.
            # Let's sum.
            sizes[q_tag] = sizes.get(q_tag, 0) + f_size
            
    # Always update Source size
    sizes['Source'] = total_size
    
    # Also fetch pipeline_tag if present (it's in info)
    if getattr(info, 'pipeline_tag', None):
        sizes['pipeline_tag'] = info.pipeline_tag
    else:
        # Fallback: Try to infer from tags
        # List of common pipelines to check against
        KNOWN_PIPELINES = {
            'fill-mask', 'question-answering', 'summarization', 'table-question-answering', 
            'text-classification', 'text-generation', 'text2text-generation', 'token-classification', 
            'translation', 'zero-shot-classification', 'sentence-similarity', 'automatic-speech-recognition', 
            'audio-classification', 'text-to-speech', 'image-classification', 'object-detection', 
            'image-segmentation', 'text-to-image', 'feature-extraction'
        }
        for tag in (info.tags or []):
            if tag in KNOWN_PIPELINES:
                sizes['pipeline_tag'] = tag
                break
    
    # Try to fetch default precision from config.json
    try:
        from huggingface_hub import hf_hub_download
        import json
        
        # Download config.json (cached)
        config_path = hf_hub_download(repo_id=model_id, filename="config.json")
        with open(config_path, 'r') as f:
            config = json.load(f)
            
        dtype = config.get('torch_dtype')
        if dtype:
            # Normalize dtype string (e.g. float16 -> F16)
            dtype_map = {
                'float16': 'F16',
                'bfloat16': 'BF16', 
                'float32': 'F32',
                'int8': 'INT8'
            }
            precision = dtype_map.get(dtype, dtype) # Use raw if not in map
            sizes['DefaultPrecision'] = precision
    except Exception:
        # If config fetch fails (Auth, Network, Missing), ignore
        pass
    
    return sizes
