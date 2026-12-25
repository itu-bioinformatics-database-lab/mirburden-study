"""Download the ROSMAP inputs from Synapse (AD Knowledge Portal). Access requires a Synapse account and the
approved ROSMAP data use agreement.

usage:  export SYNAPSE_AUTH_TOKEN=...      (a personal access token with download scope; never store it in a file)
        python scripts/fetch_rosmap.py --project PROJECT

Downloads (Synapse IDs as used by the pipeline):
  syn3191087   ROSMAP_clinical.csv                       -> data/synapse/
  syn3387325   NanoString nCounter miRNA (folder with ROSMAP_arraymiRNA.gct, syn3387327)  -> data/rosmap_omics/nanostring/
  syn21323366  ROSMAP biospecimen metadata                -> data/rosmap_omics/biospecimen/
  syn51247298  DLPFC small RNA sequencing (counts and sample tables)  -> data/synapse_smallrna/
Add the ROSMAP ID key (ROSMAP_IDkey.csv, ROSMAP metadata folder of the AD Knowledge Portal) to data/rosmap_omics/idkey/
with --idkey SYNID, or copy it there yourself; the pipeline maps NanoString arrays to people through it and the
biospecimen table.
"""
import argparse
import os
import re
import sys

OK = re.compile(r"\.(csv|tsv|txt|xlsx|xls|gct)(\.gz)?$", re.I)
BAD = re.compile(r"fastq|\.fq|\.bam|\.bai|\.cram|\.raw$|psm|peptide", re.I)
TARGETS = [("syn3191087", "data/synapse"), ("syn3387325", "data/rosmap_omics/nanostring"),
           ("syn21323366", "data/rosmap_omics/biospecimen"), ("syn51247298", "data/synapse_smallrna")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--idkey", help="Synapse ID of ROSMAP_IDkey.csv")
    a = ap.parse_args()
    token = os.environ.get("SYNAPSE_AUTH_TOKEN")
    if not token:
        sys.exit("set SYNAPSE_AUTH_TOKEN first (Synapse > Account Settings > Personal Access Tokens)")
    try:
        import synapseclient
    except ImportError:
        sys.exit("pip install synapseclient")
    syn = synapseclient.Synapse(silent=True)
    syn.login(authToken=token, silent=True)
    targets = list(TARGETS) + ([(a.idkey, "data/rosmap_omics/idkey")] if a.idkey else [])

    def walk(eid, dest, depth=0):
        e = syn.get(eid, downloadFile=False)
        kind = type(e).__name__
        if kind in ("Folder", "Project") and depth < 3:
            for ch in syn.getChildren(eid):
                walk(ch["id"], dest, depth + 1)
        elif kind == "File":
            size = (e.get("_file_handle") or {}).get("contentSize") or 0
            if OK.search(e.name) and not BAD.search(e.name) and size < 3e9:
                os.makedirs(dest, exist_ok=True)
                if os.path.exists(os.path.join(dest, e.name)):
                    print("  present", e.name)
                else:
                    print("  downloading", eid, e.name, f"{size / 1e6:.1f} MB", flush=True)
                    syn.get(eid, downloadLocation=dest, ifcollision="keep.local")
            else:
                print("  skipped", eid, e.name)

    bad = []
    for sid, sub in targets:
        print(f"{sid} -> {sub}")
        try:
            walk(sid, os.path.join(os.path.abspath(a.project), sub))
        except Exception as ex:  # noqa: BLE001
            bad.append(sid)
            print(f"  could not download {sid}: {ex}")
    print("done" if not bad else f"not downloaded: {', '.join(bad)} (check your access to ROSMAP on Synapse)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
