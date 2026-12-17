#! /bin/bash
# Removes the old log archive that the --hf-dataset download of datht/unified-ie (download.txt) unpacks into logs/:
# the dated folders logs/20*/, logs/partial_snapshots/ and logs/README.md. They are copies of the HF repo, so
# nothing is lost. The runner skips uploading logs/ above 25 MB, and this archive alone is ~80 MB.
# The console logs of the runs on this server (logs/*.log and the .run*_started markers at the top of logs/) stay.
# Run again after every new --hf-dataset download.
cd "$(dirname "$0")"
[ -d logs ] || { echo "no logs/ folder"; exit 0; }
echo "logs/ before: $(du -sh logs | cut -f1)"
for d in logs/20*/ logs/partial_snapshots/ logs/README.md; do
    [ -e "${d}" ] || continue
    echo "remove ${d}"
    rm -rf "${d}"
done
echo "logs/ after: $(du -sh logs | cut -f1)"
ls -A logs
