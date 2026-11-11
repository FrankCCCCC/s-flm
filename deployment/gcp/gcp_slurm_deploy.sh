#!/bin/bash
# Create or update the Slurm cluster of ml_slurm_hyperdlm.yaml. The storage deployment (gcp_storage_deploy_hdd.sh
# or gcp_storage_deploy_ssd.sh) must exist: this looks up its /home Filestore IP, passes it to the blueprint as
# vars.home_server_ip, and deploys. Extra arguments go to `gcluster deploy`, e.g.
#   bash gcp_slurm_deploy.sh --skip packer     # keep the current image (not on the first deploy: no image yet)
#   STORAGE=ssd bash gcp_slurm_deploy.sh       # mount the SSD storage instead of the HDD one
set -euo pipefail
cd "$(dirname "$0")"

PROJECT=leave-one-out   # must match the blueprints' vars
ZONE=us-central1-a
STORAGE=${STORAGE:-hdd}   # hdd | ssd: which storage deployment provides /home
FILESTORE=hyperdlm-home-${STORAGE}

IP=$(gcloud filestore instances describe "${FILESTORE}" --zone "${ZONE}" --project "${PROJECT}" \
  --format='value(networks[0].ipAddresses[0])') \
  || { echo "no Filestore ${FILESTORE} in ${ZONE}: run gcp_storage_deploy_${STORAGE}.sh first" >&2; exit 1; }
[[ "${IP}" =~ ^[0-9]+(\.[0-9]+){3}$ ]] || { echo "unexpected Filestore IP '${IP}' for ${FILESTORE}" >&2; exit 1; }
echo "home Filestore ${FILESTORE}: ${IP}"

gcluster create ml_slurm_hyperdlm.yaml -w --vars "home_server_ip=${IP}"
gcluster deploy ml-slurm-hyperdlm "$@"
