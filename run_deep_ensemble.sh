#!/bin/bash
set -e

# ==============================================================================
# PARAMETERS & PARSING
# ==============================================================================
GPU_DEV="1"
EPOCHS="50"       # Default epochs

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --gpu) GPU_DEV="$2"; shift ;;
    -e|--epochs) EPOCHS="$2"; shift ;;
    *) echo "Unknown parameter: $1"; exit 1 ;;
  esac
  shift
done

DATASET_ID="005"
DATASET_NAME="Dataset005_Fibrosis"
DATASET_NAME_SUBSET="${DATASET_NAME}"
REPO_ROOT="/home/vincent/repos/BrainFM4Challenges"
RAW_BASE="${REPO_ROOT}/nnUNet_raw"
RAW="${RAW_BASE}"
PLAN="ptPlans__fibrosis_segmentation____Spacing__1.00_1.00_1.00___Norm__Z_Z_Z_Z"
TRAIN_CMD="nnUNetv2_train_pretrained"

RESULTS_BASE="${REPO_ROOT}/nnUNet_results_pretrained/ensemble_results_${EPOCHS}ep"
PRED_BASE="/mnt/nas6/data/BrainFM4Challenges_nnUNet_predictions/${DATASET_NAME}/all_predictions/${DATASET_NAME}/ensemble_pretrained_${EPOCHS}ep"
PREPROCESSED="${REPO_ROOT}/nnUNet_preprocessed_pretrained"

TRAINER="PretrainedTrainer_${EPOCHS}ep"

MOUNT_FLAGS=(
  -v "${RAW}:/opt/nnunet_resources/nnUNet_raw"
  -v "${PREPROCESSED}:/opt/nnunet_resources/nnUNet_preprocessed"
)

mkdir -p "${PREPROCESSED}" "${RESULTS_BASE}"/model{0,1,2,3,4} "${PRED_BASE}"/model{0,1,2,3,4} "${PRED_BASE}/ensemble_output"

echo "============================================================"
echo " Running Pretrained Deep Ensemble on ${DATASET_NAME_SUBSET}"
echo " TRAINER: ${TRAINER} (${EPOCHS} Epochs) | GPU: ${GPU_DEV}"
echo " Preprocessed Dir: ${PREPROCESSED}"
echo "============================================================"

# -----------------------------------------------------------------------------
# STEP 1: Preprocessing & Experiment Planning
# -----------------------------------------------------------------------------
if [ ! -f "${PREPROCESSED}/${DATASET_NAME_SUBSET}/${PLAN}.json" ]; then
  echo "Step 1a: Extracting dataset fingerprint..."
  docker run --gpus "device=${GPU_DEV}" --rm \
    --user $(id -u):$(id -g) -e USER=vincent -e LOGNAME=vincent -e HOME=/tmp \
    "${MOUNT_FLAGS[@]}" \
    petermcgor/nnunetv2:1.1.0-nnssl \
    nnUNetv2_extract_fingerprint -d ${DATASET_ID}

  echo "Step 1b: Planning experiment..."
  docker run --gpus "device=${GPU_DEV}" --rm \
    --user $(id -u):$(id -g) -e USER=vincent -e LOGNAME=vincent -e HOME=/tmp \
    "${MOUNT_FLAGS[@]}" \
    petermcgor/nnunetv2:1.1.0-nnssl \
    nnUNetv2_plan_experiment -d ${DATASET_ID}

  echo "Step 1c: Preprocessing for pretrained model..."
  docker run --gpus "device=${GPU_DEV}" --rm \
    --user $(id -u):$(id -g) -e USER=vincent -e LOGNAME=vincent -e HOME=/tmp \
    "${MOUNT_FLAGS[@]}" \
    petermcgor/nnunetv2:1.1.0-nnssl \
    nnUNetv2_preprocess_like_nnssl -np 8 -d ${DATASET_ID} -n fibrosis_segmentation \
      -pc /opt/nnunet_resources/models/BaseMAETrainerExtendedHealth__nnsslPlans__onemmiso/fold_all/checkpoint_best.pth \
      -am "like_pretrained"
fi

# Always recreate gt_segmentations cleanly
echo "Setting up gt_segmentations directory..."
rm -rf "${PREPROCESSED}/${DATASET_NAME_SUBSET}/gt_segmentations"
mkdir -p "${PREPROCESSED}/${DATASET_NAME_SUBSET}/gt_segmentations"
cp -r "${RAW}/${DATASET_NAME_SUBSET}/labelsTr/"* "${PREPROCESSED}/${DATASET_NAME_SUBSET}/gt_segmentations/"

# -----------------------------------------------------------------------------
# STEP 2: Train 5 Models
# -----------------------------------------------------------------------------
for model in 0 1 2 3 4; do
  echo "Training deep ensemble model ${model}..."
  docker run --gpus "device=${GPU_DEV}" --rm --ipc=host \
    --user $(id -u):$(id -g) -e USER=vincent -e LOGNAME=vincent -e HOME=/tmp \
    "${MOUNT_FLAGS[@]}" \
    -v "${RESULTS_BASE}/model${model}:/opt/nnunet_resources/nnUNet_results" \
    petermcgor/nnunetv2:1.1.0-nnssl \
    ${TRAIN_CMD} ${DATASET_ID} 3d_fullres all -p "${PLAN}" -tr "${TRAINER}" --npz
done

# -----------------------------------------------------------------------------
# STEP 3: Predict Each Model
# -----------------------------------------------------------------------------
for model in 0 1 2 3 4; do
  echo "Predicting with deep ensemble model ${model}..."
  docker run --gpus "device=${GPU_DEV}" --rm --ipc=host \
    --user $(id -u):$(id -g) -e USER=vincent -e LOGNAME=vincent -e HOME=/tmp \
    "${MOUNT_FLAGS[@]}" \
    -v "${RESULTS_BASE}/model${model}:/opt/nnunet_resources/nnUNet_results" \
    -v "${PRED_BASE}/model${model}:/predictions" \
    petermcgor/nnunetv2:1.1.0-nnssl \
    nnUNetv2_predict -i "/opt/nnunet_resources/nnUNet_raw/${DATASET_NAME_SUBSET}/imagesTs" \
      -o /predictions -d ${DATASET_ID} -c 3d_fullres -f all -p "${PLAN}" -tr "${TRAINER}" \
      --save_probabilities -npp 1 -nps 1
done

# -----------------------------------------------------------------------------
# STEP 4: Ensemble Models
# -----------------------------------------------------------------------------
echo "Ensembling model predictions..."
docker run --rm --ipc=host \
  --user $(id -u):$(id -g) -e USER=vincent -e LOGNAME=vincent -e HOME=/tmp \
  -v "${PRED_BASE}:/predictions" \
  petermcgor/nnunetv2:1.1.0-nnssl \
  nnUNetv2_ensemble \
    -i /predictions/model0 /predictions/model1 /predictions/model2 /predictions/model3 /predictions/model4 \
    -o /predictions/ensemble_output --save_npz

# -----------------------------------------------------------------------------
# STEP 5: Evaluate Ensemble
# -----------------------------------------------------------------------------
echo "Evaluating ensemble output..."
docker run --rm --ipc=host \
  --user $(id -u):$(id -g) -e USER=vincent -e LOGNAME=vincent -e HOME=/tmp \
  "${MOUNT_FLAGS[@]}" \
  -v "${PRED_BASE}/ensemble_output:/predictions" \
  petermcgor/nnunetv2:1.1.0-nnssl \
  nnUNetv2_evaluate_folder "/opt/nnunet_resources/nnUNet_raw/${DATASET_NAME_SUBSET}/labelsTs" /predictions \
    -djfile "/opt/nnunet_resources/nnUNet_raw/${DATASET_NAME_SUBSET}/dataset.json" \
    -pfile "/opt/nnunet_resources/nnUNet_preprocessed/${DATASET_NAME_SUBSET}/${PLAN}.json"