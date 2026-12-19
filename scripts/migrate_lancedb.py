import lancedb
from pathlib import Path
from audiobench.core.settings import get_settings

settings = get_settings()
lancedb_dir = Path(settings.data_dir) / "lancedb"
db = lancedb.connect(str(lancedb_dir))

table = db.open_table("expressions")
schema_names = table.schema.names

columns_to_add = {}
if "audio_file_id" not in schema_names:
    print("Missing audio_file_id")
    # Need to add it. LanceDB add_columns syntax:
    # table.add_columns({"audio_file_id": "CAST(NULL AS INT)"})  # or similar SQL expression
    try:
        table.add_columns({"audio_file_id": "CAST(NULL AS INT)"})
        print("Added audio_file_id")
    except Exception as e:
        print(e)
        
if "confidence" not in schema_names:
    try:
        table.add_columns({"confidence": "CAST(NULL AS FLOAT)"})
        print("Added confidence")
    except Exception as e:
        print(e)
        
if "original_language" not in schema_names:
    try:
        table.add_columns({"original_language": "CAST(NULL AS STRING)"})
        print("Added original_language")
    except Exception as e:
        print(e)
        
if "work_id" not in schema_names:
    try:
        table.add_columns({"work_id": "CAST(NULL AS INT)"})
        print("Added work_id")
    except Exception as e:
        print(e)

print("Current schema:", table.schema.names)
