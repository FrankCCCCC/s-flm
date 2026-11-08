gcloud filestore instances describe hyperdlm-home --zone us-central1-a --project hyper-dlm \
  --format='value(networks[0].ipAddresses[0])'
# 2. put that IP into vars.home_server_ip in gcp/ml-slurm-hyperdlm.yaml (currently SET_ME)
# 3. cluster, as often as you like
gcluster create gcp/ml-slurm-hyperdlm.yaml -w
gcluster deploy ml-slurm-hyperdlm