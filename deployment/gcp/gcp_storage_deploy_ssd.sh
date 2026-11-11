# 1. storage, once
cd "$(dirname "$0")"
gcluster create hyperdlm_storage_ssd.yaml
gcluster deploy hyperdlm-storage-ssd
gcloud filestore instances describe hyperdlm-home-ssd --zone us-central1-a --project leave-one-out \
  --format='value(networks[0].ipAddresses[0])'