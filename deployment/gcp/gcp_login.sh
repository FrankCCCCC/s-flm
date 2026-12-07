# Log in to gcloud and make PROJECT_ID the default project and the ADC quota project.
# Usage: bash gcp_login.sh PROJECT_ID     (e.g. bash gcp_login.sh leave-one-out)
PROJECT_ID=${1:?usage: bash gcp_login.sh PROJECT_ID}
gcloud auth login
gcloud auth application-default login
gcloud config set project "${PROJECT_ID}"
gcloud auth application-default set-quota-project "${PROJECT_ID}"
