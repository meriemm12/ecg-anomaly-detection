from pathlib import Path
import wfdb

folder = Path(__file__).resolve().parent / "mitdb"
wfdb.dl_database("mitdb", dl_dir=str(folder))
print("Downloaded to", folder)