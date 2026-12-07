# GPU capacity and quotas on GCP

**Purpose:** where project `leave-one-out` can get A100 and L4 GPUs, how to check how likely you are to get one right now, and how to raise a quota.

**For:** people who deploy the Slurm cluster in this folder or choose where to run GPU jobs on GCP.

**Last updated:** 2026-11-11. Quotas and capacity scores were read at 16:50 UTC that day. Capacity changes by the hour, so rerun the commands below before you decide.

**Read something else if:** you want to deploy, update or use the cluster: read [readme.md](readme.md). For the rules on *when* GCP may be used, read the "GCP Slurm" section of [Agent.md](../../Agent.md).

## Contents

1. [Overview](#overview)
2. [The project can only use US locations](#the-project-can-only-use-us-locations)
3. [Quota in each US region](#quota-in-each-us-region)
4. [Zones that offer each GPU machine type](#zones-that-offer-each-gpu-machine-type)
5. [Spot capacity scores on 2026-11-11](#spot-capacity-scores-on-2026-11-11)
6. [Check how likely you are to get a GPU](#check-how-likely-you-are-to-get-a-gpu)
7. [Raise a quota](#raise-a-quota)
8. [Know what these numbers do not tell you](#know-what-these-numbers-do-not-tell-you)

## Overview

- **Location:** project `leave-one-out` may only create resources in US locations. Cornell's organization policy blocks Europe and Asia, even where we hold quota.
- **A100 40GB** (machine type `a2-highgpu`): offered in us-central1, us-east1, us-west1, us-west3 and us-west4. Quota is 32 on-demand and 128 spot GPUs in each of those regions.
- **A100 80GB** (machine type `a2-ultragpu`): offered in us-central1, us-east4 and us-east5. Quota is 16 on-demand and 64 spot in us-central1, and 8 and 32 in us-east4 and us-east5.
- **Capacity:** on 2026-11-11 no US zone scored high for an 8-GPU A100 VM. 1-GPU A100 40GB VMs scored high in us-west1-b and us-west4-b, and 1-GPU A100 80GB VMs in us-east5-a.
- **Quota requests:** all 40 requests for this project were approved within minutes on 2026-11-10.
- **Quota is not capacity:** a quota is the most you are *allowed* to run. Whether Google has free machines is a separate question, answered only by the capacity advisor or by trying.

## The project can only use US locations

The organization policy `constraints/gcp.resourceLocations` is inherited from cornell.edu. It allows 81 location values, all in the US: regions us-central1, us-central2, us-central6, us-east1, us-east4, us-east5, us-south1, us-west1, us-west2, us-west3, us-west4 and us-west8, their zones, and US multi-regions.

A deploy to any other region fails, even though Google approved europe-west4 quota for this project. Only Cornell's GCP organization administrators can grant an exception.

To check the policy yourself:

```bash
gcloud resource-manager org-policies describe constraints/gcp.resourceLocations \
  --project leave-one-out --effective
```

## Quota in each US region

Each GPU cell reads **on-demand / spot**. Read on 2026-11-11.

| Region | A100 40GB | A100 80GB | A2 vCPUs |
|---|---|---|---|
| us-central1 | 32 / 128 | 16 / 64 | 2000 |
| us-east1 | 32 / 128 | 0 / 0 | 1000 |
| us-east4 | 16 / 64 | 8 / 32 | 1000 |
| us-east5 | 16 / 64 | 8 / 32 | 1000 |
| us-south1 | 16 / 64 | 0 / 0 | 192 |
| us-west1 | 32 / 128 | 0 / 0 | 1000 |
| us-west2 | 16 / 64 | 0 / 0 | 192 |
| us-west3 | 32 / 128 | 0 / 0 | 1000 |
| us-west4 | 32 / 128 | 0 / 0 | 1000 |

Quota in a region is only usable where that region offers the machine type. us-east4, us-east5, us-south1 and us-west2 have A100 40GB quota but offer no `a2-highgpu` VMs. See [Zones that offer each GPU machine type](#zones-that-offer-each-gpu-machine-type).

| Region | L4 | N2 vCPUs | C2 vCPUs | Other vCPUs |
|---|---|---|---|---|
| us-central1 | 50 / 96 | 3000 | 500 | 3000 |
| us-east1 | 64 / 64 | 3000 | 500 | 3000 |
| us-east4 | 64 / 64 | 3000 | 500 | 3000 |
| us-east5 | 16 / 16 | 1500 | 500 | 300 |
| us-south1 | 16 / 16 | 1500 | 500 | 750 |
| us-west1 | 64 / 64 | 1500 | 300 | 1500 |
| us-west2 | 16 / 16 | 500 | 500 | 1500 |
| us-west3 | 16 / 16 | 500 | 500 | 1500 |
| us-west4 | 64 / 64 | 1500 | 500 | 1500 |

"Other vCPUs" is the regional `CPUS` quota. It covers machine families that have no CPU quota of their own, such as G2 (the L4 VMs); A2, N2 and C2 VMs count only against their own column. Across all regions the project may use at most 3,000 GPUs and 3,000 vCPUs.

Each part of the cluster uses these quotas:

| Cluster part | Machine type | Quotas it uses |
|---|---|---|
| a100-40g-* | a2-highgpu-1g / -8g | A100 40GB, A2 vCPUs |
| a100-80g-* | a2-ultragpu-1g / -8g | A100 80GB, A2 vCPUs |
| l4 | g2-standard-8 | L4, Other vCPUs |
| cpu | n2-standard-32 | N2 vCPUs |
| controller | c2-standard-4 | C2 vCPUs |

An 8-GPU A2 VM has 96 vCPUs, and a 1-GPU A2 VM has 12. With 1000 A2 vCPUs a region fits ten 8-GPU VMs at once.

To read one region's quotas (limit and current usage):

```bash
gcloud compute regions describe us-east5 --project leave-one-out --flatten=quotas \
  --format='table(quotas.metric,quotas.limit,quotas.usage)' \
  | grep -E 'METRIC|A100|L4|A2_CPUS|^CPUS |N2_CPUS|C2_CPUS' | grep -v COMMITTED
```

To read the project-wide caps:

```bash
PROJECT=leave-one-out
TOK=$(gcloud auth print-access-token)
for Q in GPUS-ALL-REGIONS-per-project CPUS-ALL-REGIONS-per-project; do
  curl -s -H "Authorization: Bearer $TOK" -H "x-goog-user-project: $PROJECT" \
    "https://cloudquotas.googleapis.com/v1/projects/$PROJECT/locations/global/services/compute.googleapis.com/quotaInfos/$Q" \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["quotaId"], [i["details"]["value"] for i in d["dimensionsInfos"]])'
done
```

## Zones that offer each GPU machine type

US zones only. The 1-GPU and 8-GPU sizes of each type are offered in the same zones.

| Machine type | GPU | US zones |
|---|---|---|
| a2-highgpu-1g, -8g | A100 40GB | us-central1-a, -b, -c, -f; us-east1-b; us-west1-b; us-west3-b; us-west4-b |
| a2-ultragpu-1g, -8g | A100 80GB | us-central1-a, -c; us-east4-c; us-east5-a, -b |
| g2-standard-8 | L4 | us-central1-a, -b, -c; us-east1-b, -c, -d; us-east4-a, -c; us-west1-a, -b, -c; us-west4-a, -c |

To list the zones for one machine type:

```bash
gcloud compute machine-types list --project leave-one-out \
  --filter='name=a2-ultragpu-8g AND zone~^us-' --format='value(zone)'
```

## Spot capacity scores on 2026-11-11

Scores from the Compute Engine capacity advisor for one **spot** VM, read at 16:50 UTC. The score is how likely Google thinks the request is to succeed; the uptime is roughly how long a spot VM is expected to run before it is preempted.

| Machine type | Zone | Score | Uptime |
|---|---|---|---|
| a2-highgpu-1g | us-central1-c | 0.9 | 60s |
| a2-highgpu-1g | us-west1-b | 0.9 | 600s |
| a2-highgpu-1g | us-west4-b | 0.9 | 600s |
| a2-highgpu-1g | us-central1-a, -b, -f; us-east1-b; us-west3-b | 0.1 | 60s |
| a2-highgpu-8g | us-west1-b, us-west3-b | 0.1 | 60s |
| a2-ultragpu-1g | us-east5-a | 0.9 | 3600s |
| a2-ultragpu-1g | us-central1-a, -c; us-east4-c | 0.1 | 60s |
| a2-ultragpu-8g | us-central1-a, -c; us-east4-c; us-east5-a | 0.1 | 60s |
| g2-standard-8 | us-east1-c | 0.9 | 600s |
| g2-standard-8 | us-central1-a | 0.5 | 60s |
| g2-standard-8 | us-central1-c | 0.1 | 60s |

The advisor could not score the other zones that offer these types. It answered "Machine specification is not supported in locations" for:

- a2-highgpu-8g in us-central1 (all four zones), us-east1-b and us-west4-b
- a2-ultragpu-1g and -8g in us-east5-b
- g2-standard-8 in every listed zone except us-central1-a, us-central1-c and us-east1-c

Scores move quickly. At 23:30 UTC the day before, a2-ultragpu-8g in us-east5-a scored 0.9 with 600s uptime; 17 hours later it scored 0.1. A rerun for a2-highgpu-1g about 20 minutes after the table was read already differed: us-central1-c fell to 0.5, us-central1-a, -b, -f and us-east1-b rose to 0.5, and us-west4-b's uptime rose to 3600s.

## Check how likely you are to get a GPU

The capacity advisor is a beta Compute Engine REST method. It needs only your normal gcloud login and works without `gcloud beta`.

It answers with an `obtainability` score between 0 and 1 and an `estimatedUptime`. So far it has only returned 0.1, 0.5 or 0.9, and 60s, 600s or 3600s. Treat 0.9 as "likely now", 0.5 as "maybe" and 0.1 as "unlikely".

### Score one machine type in one zone

```bash
PROJECT=leave-one-out
ZONE=us-east5-a
MT=a2-ultragpu-8g
TOK=$(gcloud auth print-access-token)
curl -s -X POST -H "Authorization: Bearer $TOK" -H "Content-Type: application/json" \
  "https://compute.googleapis.com/compute/beta/projects/$PROJECT/regions/${ZONE%-*}/advice/capacity" \
  -d '{"distributionPolicy": {"targetShape": "ANY_SINGLE_ZONE", "zones": [{"zone": "projects/'$PROJECT'/zones/'$ZONE'"}]},
       "instanceProperties": {"scheduling": {"provisioningModel": "SPOT"}},
       "instanceFlexibilityPolicy": {"instanceSelections": {"only": {"machineTypes": ["'$MT'"]}}},
       "size": 1}'
```

A successful answer looks like this:

```json
{
  "recommendations": [
    {
      "scores": {"obtainability": 0.1, "estimatedUptime": "60s"},
      "shards": [{"zone": ".../zones/us-east5-a", "machineType": "a2-ultragpu-8g",
                  "instanceCount": 1, "provisioningModel": "SPOT"}]
    }
  ]
}
```

The region in the URL must be the zone's region; `${ZONE%-*}` cuts `us-east5-a` down to `us-east5`. Change `size` to ask about several VMs at once.

### Score every zone that offers a machine type

```bash
PROJECT=leave-one-out
MT=a2-highgpu-1g
TOK=$(gcloud auth print-access-token)
for ZONE in $(gcloud compute machine-types list --project $PROJECT \
    --filter="name=$MT AND zone~^us-" --format='value(zone)'); do
  curl -s -X POST -H "Authorization: Bearer $TOK" -H "Content-Type: application/json" \
    "https://compute.googleapis.com/compute/beta/projects/$PROJECT/regions/${ZONE%-*}/advice/capacity" \
    -d '{"distributionPolicy": {"targetShape": "ANY_SINGLE_ZONE", "zones": [{"zone": "projects/'$PROJECT'/zones/'$ZONE'"}]},
         "instanceProperties": {"scheduling": {"provisioningModel": "SPOT"}},
         "instanceFlexibilityPolicy": {"instanceSelections": {"only": {"machineTypes": ["'$MT'"]}}},
         "size": 1}' \
  | python3 -c '
import json, sys
d = json.load(sys.stdin); r = d.get("recommendations")
print(sys.argv[1], sys.argv[2], *(r[0]["scores"].values() if r else ["n/a:", d.get("error", {}).get("message", "")[:70]]))
' "$MT" "$ZONE"
done
```

The access token lasts one hour; rerun `gcloud auth print-access-token` for a longer scan.

### Limits of the advisor

- It scores **spot** VMs only. There is no score for on-demand VMs. The only way to test on-demand capacity is to create the VM: a stockout fails with `ZONE_RESOURCE_POOL_EXHAUSTED` ("does not have enough resources available"). A spot score does not predict on-demand capacity: at 00:40 UTC on 2026-11-11 an on-demand a2-highgpu-4g was out of stock in all four us-central1 zones, while us-central1-f scored 0.9 for spot.
- It ignores your quota and the organization policy. It scored europe-west4 at 0.9, where this project cannot deploy.
- Some zone and machine-type pairs return "not supported" even though the zone offers the machine type.

## Raise a quota

You can ask in the Cloud console or through the Cloud Quotas API. Either way, Google reviews the request, usually automatically within minutes, and emails the contact address.

### In the Cloud console

1. Open **IAM & Admin → Quotas & System Limits** for project `leave-one-out`.
2. Filter by the quota name (for example "NVIDIA A100 80GB GPUs") and the region.
3. Select the row, choose **Edit**, enter the new value and a short justification, and submit.

### With the Cloud Quotas API

The API must be enabled once in the project:

```bash
gcloud services enable cloudquotas.googleapis.com --project leave-one-out
```

The API names quotas differently from `gcloud compute regions describe`:

| Metric in `regions describe` | Quota ID in the API |
|---|---|
| NVIDIA_A100_GPUS | NVIDIA-A100-GPUS-per-project-region |
| PREEMPTIBLE_NVIDIA_A100_GPUS | PREEMPTIBLE-NVIDIA-A100-GPUS-per-project-region |
| NVIDIA_A100_80GB_GPUS | NVIDIA-A100-80GB-GPUS-per-project-region |
| PREEMPTIBLE_NVIDIA_A100_80GB_GPUS | PREEMPTIBLE-NVIDIA-A100-80GB-GPUS-per-project-region |
| NVIDIA_L4_GPUS | NVIDIA-L4-GPUS-per-project-region |
| PREEMPTIBLE_NVIDIA_L4_GPUS | PREEMPTIBLE-NVIDIA-L4-GPUS-per-project-region |
| A2_CPUS | A2-CPUS-per-project-region |
| CPUS | CPUS-per-project-region |

Ask for a new value:

```bash
PROJECT=leave-one-out
TOK=$(gcloud auth print-access-token)
EMAIL=$(gcloud config get-value account)
curl -s -X POST -H "Authorization: Bearer $TOK" -H "Content-Type: application/json" \
  -H "x-goog-user-project: $PROJECT" \
  "https://cloudquotas.googleapis.com/v1/projects/$PROJECT/locations/global/quotaPreferences" \
  -d '{"service": "compute.googleapis.com",
       "quotaId": "NVIDIA-A100-80GB-GPUS-per-project-region",
       "dimensions": {"region": "us-east5"},
       "quotaConfig": {"preferredValue": "16"},
       "contactEmail": "'$EMAIL'",
       "justification": "Academic ML research at Cornell: training diffusion language models on a Slurm cluster of 1-GPU and 8-GPU A100 VMs. Spot jobs checkpoint and resume."}'
```

Keep the `x-goog-user-project` header. Without it, the request counts against gcloud's own client project and soon hits its "Quota Increase Requests per day" limit. For a project-wide quota (`GPUS-ALL-REGIONS-per-project` or `CPUS-ALL-REGIONS-per-project`), send `"dimensions": {}`.

If a request for the same quota and region already exists, the create fails. List the existing requests, then update the one you want:

```bash
# list: ID, quota, region, value asked, value granted
curl -s -H "Authorization: Bearer $TOK" -H "x-goog-user-project: $PROJECT" \
  "https://cloudquotas.googleapis.com/v1/projects/$PROJECT/locations/global/quotaPreferences?pageSize=500" \
  | python3 -c '
import json, sys
for p in json.load(sys.stdin).get("quotaPreferences", []):
    c = p["quotaConfig"]
    print(p["name"].split("/")[-1], p["quotaId"], p.get("dimensions", {}).get("region", "global"),
          c.get("preferredValue"), c.get("grantedValue"), "pending" if p.get("reconciling") else "")'

# update: put the ID from the list into PREF
PREF=REPLACE_WITH_ID
curl -s -X PATCH -H "Authorization: Bearer $TOK" -H "Content-Type: application/json" \
  -H "x-goog-user-project: $PROJECT" \
  "https://cloudquotas.googleapis.com/v1/projects/$PROJECT/locations/global/quotaPreferences/$PREF?updateMask=quotaConfig.preferredValue,contactEmail,justification" \
  -d '{"quotaConfig": {"preferredValue": "16"}, "contactEmail": "'$EMAIL'",
       "justification": "Academic ML research at Cornell: training diffusion language models on A100 VMs."}'
```

The listing shows the result. `grantedValue` equal to `preferredValue` means approved; a lower `grantedValue` means partly or fully denied, and `stateDetail` may say why. "pending" means Google is still reviewing. The new limit also shows in `gcloud compute regions describe` once granted.

### What happened with past requests

- **leave-one-out, 2026-11-10:** 40 requests for A100 40GB, A100 80GB, L4 and A2 vCPUs in US regions and europe-west4. All were approved within minutes.
- **hyper-dlm (the previous project), 2026-11-09 and 2026-11-10:** every A100 increase was denied within minutes, even small steps. Some CPU increases were approved (A2 vCPUs, all-region vCPUs); others were denied.
- **Partial grants happen:** the us-east5 `CPUS` request in leave-one-out asked for 384 and was granted 300.
- **Approval ignores the organization policy:** europe-west4 quota was approved in leave-one-out but cannot be used.

## Know what these numbers do not tell you

- **Quota is permission, not machines.** On 2026-11-09 (project hyper-dlm) every us-central1 zone ran out of 8-GPU A100 VMs, spot and on-demand, while quota allowed them.
- **Scores are a snapshot.** The same zone moved from 0.9 to 0.1 within a day, and scores changed within 20 minutes. Rescan before choosing a region.
- **On-demand has no score.** Only trying to create the VM tells you whether on-demand capacity is there.
- **A high spot score with short uptime** (60s) means you will likely get the VM but lose it soon. Long jobs need checkpoints and resumption, as the Slurm cluster provides.
