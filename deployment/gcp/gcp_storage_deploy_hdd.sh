# 1. storage, once
gcluster create gcp/hyperdlm-storage-hdd.yaml
gcluster deploy hyperdlm-storage-hdd
gcloud filestore instances describe hyperdlm-home --zone us-central1-a --project hyper-dlm \
  --format='value(networks[0].ipAddresses[0])'