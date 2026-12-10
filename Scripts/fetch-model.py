"""Resume bounded HTTP ranges from the pinned HF revision and verify each completed file."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.request import Request, urlopen

manifest = json.loads(Path(__file__).with_name("model-manifest.json").read_text())
revision = manifest["revision"]
base = f"https://huggingface.co/{manifest['model']}/resolve/{revision}/"
chunk = 8 * 1024 * 1024
parser = argparse.ArgumentParser()
parser.add_argument("directory",type=Path)
parser.add_argument("--only")
parser.add_argument("--workers",type=int,default=8)
parser.add_argument("--parallel-files",type=int,default=1)
parser.add_argument("--limit",type=int,help="Fetch at most this many ranges; useful when measuring transfer speed")
args = parser.parse_args()
root = args.directory
root.mkdir(parents=True,exist_ok=True)
cache = root/".range-cache";cache.mkdir(exist_ok=True)
if not 1<=args.workers<=32 or not 1<=args.parallel_files<=7 or args.workers*args.parallel_files>40:
    parser.error("Use 1 to 32 workers per file, up to 7 files and at most 40 simultaneous requests")
def download(entry):
    name,size = entry["name"],entry["bytes"]
    final = root/name
    if final.exists() and final.stat().st_size==size: return
    data = cache/(name+".partial")
    journal = cache/(name+".json")
    pieces = (size+chunk-1)//chunk
    done = set()
    if data.exists() and journal.exists(): done=set(json.loads(journal.read_text()))
    source = next((root/".cache/huggingface/download").glob("*."+entry.get("sha256","no-lfs-object")+".*.incomplete"),None)
    cloned = source is not None and not data.exists()
    if cloned:
        # Share existing extents via APFS copy-on-write; never modify HF's partial file.
        subprocess.run(["/bin/cp","-c",source,data],check=True)
    fp = os.open(data,os.O_RDWR|os.O_CREAT,0o600)
    def save():
        tmp = journal.with_suffix(".new")
        tmp.write_text(json.dumps(sorted(done)))
        tmp.replace(journal)
    def fetch(i):
        lo = i*chunk; hi = min(size,lo+chunk)-1
        for retry in range(5):
            try:
                req=Request(base+name+f"?bytes={lo}-{hi}",headers={"Range":f"bytes={lo}-{hi}"})
                with urlopen(req,timeout=150) as response:
                    if not (response.status==206 and response.headers.get("Content-Range")==f"bytes {lo}-{hi}/{size}" or response.status==200 and lo==0 and hi+1==size):
                        raise ValueError(f"Wrong range for {name}")
                    body=response.read(hi-lo+2)
                if len(body)!=hi-lo+1: raise ValueError("Incomplete range")
                if os.pwrite(fp,body,lo)!=len(body): raise OSError("Short file write")
                return i,len(body)
            except Exception:
                if retry==4: raise
                time.sleep(2**retry)
    start=time.monotonic();received=0
    try:
        if source:
            with source.open("rb") as partial:
                end = partial.seek(0,os.SEEK_END)
                for i in range(pieces):
                    lo=i*chunk; hi=min(size,lo+chunk)
                    if hi>end: break
                    if i in done: continue
                    try: hole=os.lseek(partial.fileno(),lo,os.SEEK_HOLE)
                    except OSError: break
                    if hole<hi: continue
                    if not cloned:
                        contents=os.pread(partial.fileno(),hi-lo,lo)
                        if len(contents)!=hi-lo or os.pwrite(fp,contents,lo)!=len(contents): raise OSError("Could not import local range")
                    done.add(i)
        os.ftruncate(fp,size);save()
        todo=[i for i in range(pieces) if i not in done]
        if args.limit: todo=todo[:args.limit]
        print(f"{name}: {len(done)}/{pieces} ranges present, fetching {len(todo)}",flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            jobs=[workers.submit(fetch,i) for i in todo]
            for job in as_completed(jobs):
                i,new=job.result();done.add(i);received+=new
                os.fsync(fp);save()
                if len(done)%16==0 or received==len(todo)*chunk or len(done)==pieces:
                    print(f"{name}: {len(done)}/{pieces}, {received/max(0.01,time.monotonic()-start)/1048576:.2f} MiB/s",flush=True)
    finally: os.close(fp)
    if len(done)!=pieces: return
    h=hashlib.sha256() if "sha256" in entry else hashlib.sha1()
    if "git_blob" in entry: h.update(b"blob "+str(size).encode()+b"\0")
    with data.open("rb") as f:
        for b in iter(lambda:f.read(chunk),b""): h.update(b)
    if h.hexdigest()!=entry.get("sha256",entry.get("git_blob")): raise ValueError("Digest mismatch: "+name)
    data.replace(final);journal.unlink()
    print("verified",name,flush=True)
entries=[e for e in manifest["files"] if args.only is None or args.only==e["name"]]
if not entries: parser.error("No matching files in the pinned manifest")
with ThreadPoolExecutor(max_workers=args.parallel_files) as files:
    list(files.map(download,entries))

