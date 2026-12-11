#!/bin/bash
set -e

# ==============================================================================
# PARAMETERS & PARSING
# ==============================================================================
GPU_DEV="1"
EPOCHS="50"       # Epochs of the trained Dataset004 model

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --gpu) GPU_DEV="$2"; shift ;;
    -e|--epochs) EPOCHS="$2"; shift ;;
    *) echo "Unknown parameter: $1"; exit 1 ;;
  esac
  shift
done

TRAIN_DATASET_ID="005"
TRAIN_DATASET_NAME="Dataset005_Fibrosis"
INFER_DATASET_NAME="Dataset011_Fibrosis_UCSD"

REPO_ROOT="/home/vincent/repos/BrainFM4Challenges"
RAW_BASE="${REPO_ROOT}/nnUNet_raw"
RESULTS_BASE="${REPO_ROOT}/nnUNet_results_pretrained/ensemble_results_${EPOCHS}ep"
PRED_BASE="/mnt/nas6/data/BrainFM4Challenges_nnUNet_predictions/${INFER_DATASET_NAME}/ensemble_pretrained_${EPOCHS}ep"
PREPROCESSED="${REPO_ROOT}/nnUNet_preprocessed_pretrained"
PLAN="ptPlans__fibrosis_segmentation____Spacing__1.00_1.00_1.00___Norm__Z_Z_Z_Z"
TRAINER="PretrainedTrainer_${EPOCHS}ep"

# -----------------------------------------------------------------------------
# DETECT EXISTING MODELS
# -----------------------------------------------------------------------------
EXISTING_MODELS=()
for model_path in "${RESULTS_BASE}"/model*; do
  # Check if directory exists AND is non-empty
  if [ -d "${model_path}" ] && [ -n "$(find "${model_path}" -mindepth 1 -print -quit)" ]; then
    model_name=$(basename "${model_path}")
    EXISTING_MODELS+=("${model_name}")
  fi
done

if [ ${#EXISTING_MODELS[@]} -eq 0 ]; then
  echo "Error: No non-empty model directories (model0, model1, etc.) found in ${RESULTS_BASE}"
  exit 1
fi

# EXISTING_MODELS=("model0" "model1" "model2", "model3")

# Ensure output folders exist
mkdir -p "${PRED_BASE}/ensemble_output"
for model in "${EXISTING_MODELS[@]}"; do
  mkdir -p "${PRED_BASE}/${model}"
done

echo "============================================================"
echo " Running Inference on ${INFER_DATASET_NAME}"
echo " Using Models Trained on: ${TRAIN_DATASET_NAME} (${EPOCHS} Epochs)"
echo " Found models: ${EXISTING_MODELS[*]}"
echo " GPU: ${GPU_DEV} | Predictions Path: ${PRED_BASE}"
echo "============================================================"

# -----------------------------------------------------------------------------
# STEP 1: Predict Each Existing Model
# -----------------------------------------------------------------------------
ENSEMBLE_INPUT_DIRS=()

for model in "${EXISTING_MODELS[@]}"; do
  echo "Predicting with deep ensemble model ${model}..."
  docker run --gpus "device=${GPU_DEV}" --rm --ipc=host \
    --user $(id -u):$(id -g) -e USER=vincent -e LOGNAME=vincent -e HOME=/tmp \
    -v "${RAW_BASE}:/opt/nnunet_resources/nnUNet_raw" \
    -v "${PREPROCESSED}:/opt/nnunet_resources/nnUNet_preprocessed" \
    -v "${RESULTS_BASE}/${model}:/opt/nnunet_resources/nnUNet_results" \
    -v "${PRED_BASE}/${model}:/predictions" \
    petermcgor/nnunetv2:1.1.0-nnssl \
    nnUNetv2_predict \
      -i "/opt/nnunet_resources/nnUNet_raw/${INFER_DATASET_NAME}/imagesTs" \
      -o /predictions \
      -d ${TRAIN_DATASET_ID} \
      -c 3d_fullres \
      -f all \
      -p "${PLAN}" \
      -tr "${TRAINER}" \
      --save_probabilities -npp 1 -nps 1

  ENSEMBLE_INPUT_DIRS+=("/predictions/${model}")
done

# -----------------------------------------------------------------------------
# STEP 2: Ensemble Existing Models
# -----------------------------------------------------------------------------
echo "Ensembling predictions for models: ${EXISTING_MODELS[*]}..."

if [ ${#EXISTING_MODELS[@]} -eq 1 ]; then
  echo "Only 1 model found (${EXISTING_MODELS[0]}). Copying predictions directly instead of ensembling..."
  cp -r "${PRED_BASE}/${EXISTING_MODELS[0]}"/* "${PRED_BASE}/ensemble_output/"
else
  docker run --rm --ipc=host \
    --user $(id -u):$(id -g) -e USER=vincent -e LOGNAME=vincent -e HOME=/tmp \
    -v "${PRED_BASE}:/predictions" \
    petermcgor/nnunetv2:1.1.0-nnssl \
    nnUNetv2_ensemble \
      -i "${ENSEMBLE_INPUT_DIRS[@]}" \
      -o /predictions/ensemble_output --save_npz
fi

echo "============================================================"
echo " Inference Complete!"
echo " Predictions saved in: ${PRED_BASE}/ensemble_output"
echo "============================================================"