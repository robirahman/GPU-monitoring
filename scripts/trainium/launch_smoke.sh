#!/bin/bash
# Start one Trainium1 or Inferentia2 machine, run the short check, save the results to
# S3 and terminate the machine. Run it from AWS CloudShell; this STARTS A PAID INSTANCE.
#   bash launch_smoke.sh                 # trn1.2xlarge
#   bash launch_smoke.sh inf2.xlarge
#   DRY_RUN=1 bash launch_smoke.sh       # check permissions and settings, start nothing
# The machine shuts down (and so terminates) when the check ends, or after MAX_MIN.
set -euo pipefail
TYPE="${1:-trn1.2xlarge}"
export AWS_DEFAULT_REGION="${REGION:-us-east-2}" AWS_PAGER=""
BUCKET="${BUCKET:-neuron-telemetry-66cca1259d}"; PROFILE="${PROFILE:-neuron-workstation}"
REPO="${REPO:-https://github.com/robirahman/GPU-monitoring.git}"; BRANCH="${BRANCH:-trn1-port}"
MAX_MIN="${MAX_MIN:-120}"; NAME="neuron-smoke-$TYPE"
DEST="s3://$BUCKET/neuron/smoke/$TYPE-$(date -u +%Y%m%dT%H%M%SZ)"
case "$TYPE" in trn1.*|trn1n.*|inf2.*) ;; *) echo "this script is for trn1 and inf2, not $TYPE" >&2; exit 1 ;; esac

git ls-remote --exit-code --heads "$REPO" "$BRANCH" >/dev/null || { echo "branch $BRANCH is not on $REPO; push it first" >&2; exit 1; }
RUNNING=$(aws ec2 describe-instances --query 'Reservations[].Instances[].InstanceId' --output text \
  --filters "Name=tag:Name,Values=$NAME" Name=instance-state-name,Values=pending,running)
[ -z "$RUNNING" ] || { echo "already running: $RUNNING" >&2; exit 1; }

# The last images with PyTorch 2.9 (PyTorch/XLA) are from Neuron SDK 2.31, so the SSM
# name may be gone. Then look the image up by name.
AMI=$(aws ssm get-parameter --name /aws/service/neuron/dlami/pytorch-2.9/ubuntu-24.04/latest/image_id \
  --query Parameter.Value --output text 2>/dev/null || true)
[ -n "$AMI" ] || AMI=$(aws ec2 describe-images --owners amazon --include-deprecated \
  --filters 'Name=name,Values=Deep Learning AMI Neuron PyTorch 2.9 (Ubuntu 24.04)*' Name=state,Values=available \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
case "$AMI" in ami-*) ;; *) echo "no PyTorch 2.9 Neuron image found in $AWS_DEFAULT_REGION" >&2; exit 1 ;; esac

ZONES=$(aws ec2 describe-instance-type-offerings --location-type availability-zone \
  --filters "Name=instance-type,Values=$TYPE" --query 'InstanceTypeOfferings[].Location' --output text)
[ -n "$ZONES" ] || { echo "$TYPE is not offered in $AWS_DEFAULT_REGION" >&2; exit 1; }
SUBNETS=$(aws ec2 describe-subnets --query 'Subnets[].SubnetId' --output text \
  --filters Name=default-for-az,Values=true "Name=availability-zone,Values=$(echo $ZONES | tr ' ' ,)")
[ -n "$SUBNETS" ] || { echo "no default subnet in: $ZONES" >&2; exit 1; }

USERDATA=$(mktemp); trap 'rm -f "$USERDATA"' EXIT
cat > "$USERDATA" <<BOOT
#!/bin/bash
shutdown -h +$MAX_MIN
exec > /var/log/neuron-smoke.log 2>&1
export HOME=/root AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION GIT_LFS_SKIP_SMUDGE=1
export PATH=/opt/aws/neuron/bin:\$PATH
save() { aws s3 cp --only-show-errors /var/log/neuron-smoke.log $DEST/boot.log; }
finish() { rc=\$?; echo "EXIT \$rc"; save; shutdown -h now; }
trap finish EXIT
(while sleep 60; do save; done) &
source /opt/aws_neuronx_venv_pytorch_2_9/bin/activate || exit 10
python -c 'import torch, torch_xla; print(torch.__version__, torch_xla.__version__)' || exit 11
python -c 'import pandas, pyarrow, psutil' || pip install pandas pyarrow psutil || exit 12
git clone --depth 1 --branch $BRANCH $REPO /opt/GPU-monitoring || exit 13
cd /opt/GPU-monitoring && git log --oneline -1 && neuron-ls
DUR=60 REPS=1 PREFIX=smoke_ S3_DEST=$DEST OUT_DIR=/opt/smoke scripts/trainium/queue_neuron.sh
BOOT

echo "$TYPE in $AWS_DEFAULT_REGION, image $AMI, branch $BRANCH, at most $MAX_MIN minutes"
echo "results: $DEST"
if [ -n "${DRY_RUN:-}" ]; then DRY=--dry-run; else DRY=--no-dry-run
  read -rp "Start this paid instance? [y/N] " ok; [ "$ok" = y ] || exit 1; fi
for SUBNET in $SUBNETS; do                 # one zone may have no capacity: try each
  if OUT=$(aws ec2 run-instances $DRY --image-id "$AMI" --instance-type "$TYPE" --subnet-id "$SUBNET" \
      --associate-public-ip-address --iam-instance-profile "Name=$PROFILE" --user-data "file://$USERDATA" \
      --instance-initiated-shutdown-behavior terminate --metadata-options HttpTokens=required \
      --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" \
      --query 'Instances[0].InstanceId' --output text 2>&1); then
    echo "started $OUT"
    echo "progress: aws s3 cp $DEST/boot.log - | tail"
    echo "stop it:  aws ec2 terminate-instances --region $AWS_DEFAULT_REGION --instance-ids $OUT"
    exit 0
  fi
  case "$OUT" in
    *DryRunOperation*) echo "dry run passed; nothing started"; exit 0 ;;
    *InsufficientInstanceCapacity*|*"not supported in your requested Availability Zone"*) echo "$SUBNET: no capacity" >&2 ;;
    *) echo "$OUT" >&2; exit 1 ;;          # quota and permission errors are the same in every zone
  esac
done
echo "no zone had capacity for $TYPE" >&2; exit 1
