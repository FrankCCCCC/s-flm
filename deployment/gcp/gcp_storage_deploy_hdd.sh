# 1. storage, once
cd "$(dirname "$0")"
gcluster create hyperdlm_storage_hdd.yaml
gcluster deploy hyperdlm-storage-hdd
gcloud filestore instances describe hyperdlm-home-hdd --zone us-central1-a --project hyper-dlm \
  --format='value(networks[0].ipAddresses[0])'