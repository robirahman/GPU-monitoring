# Source this. Works out the chip, rank count and software stack for this instance.
#   trn1 / trn1n / inf2 -> PyTorch/XLA, 1 physical core per rank, 16 GB per core
#   trn2 / trn3         -> native torch-neuronx, 2 physical cores per rank
_sysfs="${NEURON_SYSFS_ROOT:-/sys/devices/virtual/neuron_device}"
export INSTANCE_TYPE="${INSTANCE_TYPE:-$(cat /sys/devices/virtual/dmi/id/product_name 2>/dev/null || true)}"
DEVICES=$(find "$_sysfs" -maxdepth 1 -name 'neuron[0-9]*' 2>/dev/null | wc -l)
_phys=$(find "$_sysfs/neuron0" -maxdepth 1 -name 'neuron_core*' 2>/dev/null | wc -l)
case "$INSTANCE_TYPE" in
  trn1.*|trn1n.*) CHIP=Trainium1; _stack=xla ;;
  inf2.*)         CHIP=Inferentia2; _stack=xla ;;
  trn2*)          CHIP=Trainium2; _stack=native ;;
  trn3*)          CHIP=Trainium3; _stack=native ;;
  *) echo "not a supported Neuron instance: '$INSTANCE_TYPE'" >&2; exit 1 ;;
esac
if [ "$DEVICES" -eq 0 ] || [ "$_phys" -eq 0 ]; then echo "no Neuron devices under $_sysfs; is the driver loaded?" >&2; exit 1; fi
if [ "$_stack" = xla ]; then
  export NEURON_PHYS_PER_RANK=1 NEURON_MAX_ALLOC_MB="${NEURON_MAX_ALLOC_MB:-12288}"
else
  export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-2}"
  export NEURON_PHYS_PER_RANK="$NEURON_LOGICAL_NC_CONFIG"
  export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:---hbm-scratchpad-page-size=1024}"
  export NEURON_SCRATCHPAD_PAGE_SIZE="${NEURON_SCRATCHPAD_PAGE_SIZE:-1024}"
  export USE_NEURON_SCHEDULER_V2="${USE_NEURON_SCHEDULER_V2:-1}"
fi
BACKEND="${BACKEND:-$_stack}"
RANKS_PER_DEVICE=$((_phys / NEURON_PHYS_PER_RANK))
NPROC="${NPROC:-$((DEVICES * RANKS_PER_DEVICE))}"
SCOPE="trnT$NPROC"
