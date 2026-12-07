# 1b. us-west4 subnet + NAT + /usw4 Filestore, once: after gcp_storage_deploy_hdd.sh, before gcp_slurm_deploy.sh
cd "$(dirname "$0")"
gcluster create hyperdlm_storage_usw4.yaml
gcluster deploy hyperdlm-storage-usw4
gcloud filestore instances describe hyperdlm-usw4-hdd --zone us-west4-b --project hyper-dlm \
  --format='value(networks[0].ipAddresses[0])'
