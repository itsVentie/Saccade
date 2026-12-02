use anyhow::{anyhow, Result};
use std::collections::{HashMap, HashSet};

use crate::inference::engine::InferenceOutput;
use crate::inference::types::{BoundingBox, DetectedFace, FaceLandmarks};

#[derive(Debug, Clone)]
pub struct ScrfdAnchor {
    pub x: f32,
    pub y: f32,
    pub stride: f32,
}

#[derive(Debug, Clone)]
pub struct ScrfdConfig {
    pub strides: Vec<usize>,
    pub num_anchors: usize,
    pub score_threshold: f32,
}

impl Default for ScrfdConfig {
    fn default() -> Self {
        Self {
            strides: vec![8, 16, 32],
            num_anchors: 2,
            score_threshold: 0.5,
        }
    }
}

impl ScrfdConfig {
    fn validate(&self) -> Result<()> {
        if self.strides.is_empty() {
            return Err(anyhow!("SCRFD strides cannot be empty"));
        }

        if self.strides.contains(&0) {
            return Err(anyhow!("SCRFD stride cannot be zero"));
        }

        let mut unique_strides = HashSet::new();

        for &stride in &self.strides {
            if !unique_strides.insert(stride) {
                return Err(anyhow!("Duplicate SCRFD stride: {stride}"));
            }
        }

        if self.num_anchors == 0 {
            return Err(anyhow!("SCRFD num_anchors must be greater than zero"));
        }

        if !self.score_threshold.is_finite() || !(0.0..=1.0).contains(&self.score_threshold) {
            return Err(anyhow!(
                "Invalid SCRFD score threshold: {}",
                self.score_threshold
            ));
        }

        Ok(())
    }
}

pub struct ScrfdDecoder {
    config: ScrfdConfig,
}

impl ScrfdDecoder {
    pub fn new(config: ScrfdConfig) -> Result<Self> {
        config.validate()?;

        Ok(Self { config })
    }

    pub fn generate_anchors(
        &self,
        input_width: usize,
        input_height: usize,
    ) -> Result<Vec<ScrfdAnchor>> {
        let mut anchors = Vec::new();

        for &stride in &self.config.strides {
            anchors.extend(Self::generate_anchors_for_stride(
                input_width,
                input_height,
                stride,
                self.config.num_anchors,
            )?);
        }

        Ok(anchors)
    }

    fn generate_anchors_for_stride(
        input_width: usize,
        input_height: usize,
        stride: usize,
        num_anchors: usize,
    ) -> Result<Vec<ScrfdAnchor>> {
        if input_width == 0 || input_height == 0 {
            return Err(anyhow!("SCRFD input dimensions must be greater than zero"));
        }

        if stride == 0 || num_anchors == 0 {
            return Err(anyhow!("Stride and anchor count must be greater than zero"));
        }

        let feat_w = input_width.div_ceil(stride);
        let feat_h = input_height.div_ceil(stride);

        let capacity = feat_w
            .checked_mul(feat_h)
            .and_then(|v| v.checked_mul(num_anchors))
            .ok_or_else(|| anyhow!("SCRFD anchor count overflow"))?;

        let mut anchors = Vec::with_capacity(capacity);

        for y in 0..feat_h {
            for x in 0..feat_w {
                let anchor_x = (x * stride) as f32;
                let anchor_y = (y * stride) as f32;

                for _ in 0..num_anchors {
                    anchors.push(ScrfdAnchor {
                        x: anchor_x,
                        y: anchor_y,
                        stride: stride as f32,
                    });
                }
            }
        }

        Ok(anchors)
    }

    fn validate_output(
        output: &InferenceOutput,
        expected_rows: usize,
        expected_columns: usize,
    ) -> Result<&[f32]> {
        if output.shape.is_empty() {
            return Err(anyhow!("Output '{}' has an empty shape", output.name));
        }

        if output.shape.iter().any(|&dim| dim <= 0) {
            return Err(anyhow!(
                "Output '{}' contains an invalid dimension: {:?}",
                output.name,
                output.shape
            ));
        }

        let actual_columns = *output.shape.last().unwrap();

        if actual_columns != expected_columns as i64 {
            return Err(anyhow!(
                "Output '{}' has invalid feature dimension: expected {}, got {}",
                output.name,
                expected_columns,
                actual_columns
            ));
        }

        let actual_rows =
            output.shape[..output.shape.len() - 1]
                .iter()
                .try_fold(1usize, |acc, &dimension| {
                    let dimension = usize::try_from(dimension)
                        .map_err(|_| anyhow!("Invalid output dimension"))?;

                    acc.checked_mul(dimension)
                        .ok_or_else(|| anyhow!("Output shape overflow"))
                })?;

        if actual_rows != expected_rows {
            return Err(anyhow!(
                "Output '{}' has invalid row count: expected {}, got {}",
                output.name,
                expected_rows,
                actual_rows
            ));
        }

        let expected_elements = expected_rows
            .checked_mul(expected_columns)
            .ok_or_else(|| anyhow!("Expected tensor size overflow"))?;

        if output.data.len() != expected_elements {
            return Err(anyhow!(
                "Output '{}' has invalid data length: expected {}, got {}",
                output.name,
                expected_elements,
                output.data.len()
            ));
        }

        Ok(&output.data)
    }

    pub fn decode(
        &self,
        input_width: usize,
        input_height: usize,
        outputs: &[InferenceOutput],
    ) -> Result<Vec<DetectedFace>> {
        if outputs.is_empty() {
            return Err(anyhow!("SCRFD returned no output tensors"));
        }

        let mut outputs_by_name: HashMap<&str, &InferenceOutput> =
            HashMap::with_capacity(outputs.len());

        for output in outputs {
            if outputs_by_name
                .insert(output.name.as_str(), output)
                .is_some()
            {
                return Err(anyhow!("Duplicate SCRFD output name: '{}'", output.name));
            }
        }

        let keypoint_heads = self
            .config
            .strides
            .iter()
            .filter(|stride| {
                let name = format!("kps_{stride}");
                outputs_by_name.contains_key(name.as_str())
            })
            .count();

        let has_keypoints = if keypoint_heads == 0 {
            false
        } else if keypoint_heads == self.config.strides.len() {
            true
        } else {
            return Err(anyhow!(
                "SCRFD returned incomplete keypoint outputs: \
                 expected either zero or {} heads, got {}",
                self.config.strides.len(),
                keypoint_heads
            ));
        };

        let mut detections = Vec::new();

        for &stride in &self.config.strides {
            let score_name = format!("score_{stride}");
            let bbox_name = format!("bbox_{stride}");
            let kps_name = format!("kps_{stride}");

            let score_output = outputs_by_name
                .get(score_name.as_str())
                .copied()
                .ok_or_else(|| anyhow!("Missing required SCRFD output '{score_name}'"))?;

            let bbox_output = outputs_by_name
                .get(bbox_name.as_str())
                .copied()
                .ok_or_else(|| anyhow!("Missing required SCRFD output '{bbox_name}'"))?;

            let anchors = Self::generate_anchors_for_stride(
                input_width,
                input_height,
                stride,
                self.config.num_anchors,
            )?;

            let expected_rows = anchors.len();

            let scores = Self::validate_output(score_output, expected_rows, 1)?;

            let bboxes = Self::validate_output(bbox_output, expected_rows, 4)?;

            let keypoints = if has_keypoints {
                let output = outputs_by_name
                    .get(kps_name.as_str())
                    .copied()
                    .ok_or_else(|| anyhow!("Missing required SCRFD output '{kps_name}'"))?;

                Some(Self::validate_output(output, expected_rows, 10)?)
            } else {
                None
            };

            let head_detections = self.decode_head(&anchors, scores, bboxes, keypoints);

            detections.extend(head_detections);
        }

        Ok(detections)
    }

    fn decode_head(
        &self,
        anchors: &[ScrfdAnchor],
        raw_scores: &[f32],
        raw_bboxes: &[f32],
        raw_kps: Option<&[f32]>,
    ) -> Vec<DetectedFace> {
        let mut detections = Vec::new();

        for (i, anchor) in anchors.iter().enumerate() {
            let score = raw_scores[i];

            if !score.is_finite() || score < self.config.score_threshold {
                continue;
            }

            let bbox_offset = i * 4;
            let bbox_values = &raw_bboxes[bbox_offset..bbox_offset + 4];

            if bbox_values
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            {
                continue;
            }

            let dx1 = bbox_values[0] * anchor.stride;
            let dy1 = bbox_values[1] * anchor.stride;
            let dx2 = bbox_values[2] * anchor.stride;
            let dy2 = bbox_values[3] * anchor.stride;

            let bbox = BoundingBox {
                x1: anchor.x - dx1,
                y1: anchor.y - dy1,
                x2: anchor.x + dx2,
                y2: anchor.y + dy2,
                score,
            };

            if !bbox.x1.is_finite()
                || !bbox.y1.is_finite()
                || !bbox.x2.is_finite()
                || !bbox.y2.is_finite()
                || bbox.x1 >= bbox.x2
                || bbox.y1 >= bbox.y2
            {
                continue;
            }

            let landmarks = if let Some(kps_slice) = raw_kps {
                let kps_offset = i * 10;
                let mut points = [(0.0f32, 0.0f32); 5];
                let mut valid = true;

                for kp_idx in 0..5 {
                    let offset = kps_offset + kp_idx * 2;

                    let dx = kps_slice[offset];
                    let dy = kps_slice[offset + 1];

                    if !dx.is_finite() || !dy.is_finite() {
                        valid = false;
                        break;
                    }

                    points[kp_idx] = (anchor.x + dx * anchor.stride, anchor.y + dy * anchor.stride);
                }

                if !valid {
                    continue;
                }

                Some(FaceLandmarks { points })
            } else {
                None
            };

            detections.push(DetectedFace { bbox, landmarks });
        }

        detections
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_output(name: String, rows: usize, columns: usize, data: Vec<f32>) -> InferenceOutput {
        InferenceOutput {
            name,
            shape: vec![1, rows as i64, columns as i64],
            data,
        }
    }

    fn make_test_outputs(include_keypoints: bool) -> Vec<InferenceOutput> {
        let mut outputs = Vec::new();

        for stride in [8usize, 16, 32] {
            let feat_w = 128 / stride;
            let rows = feat_w * feat_w * 2;

            let mut scores = vec![0.0f32; rows];
            let mut bboxes = vec![0.0f32; rows * 4];
            let mut kps = vec![0.0f32; rows * 10];

            let center_x = 64 / stride;
            let center_y = 64 / stride;
            let anchor_index = (center_y * feat_w + center_x) * 2;

            scores[anchor_index] = 0.9;

            bboxes[anchor_index * 4..anchor_index * 4 + 4].copy_from_slice(&[2.0, 2.0, 2.0, 2.0]);

            if include_keypoints {
                kps[anchor_index * 10..anchor_index * 10 + 10]
                    .copy_from_slice(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            }

            outputs.push(make_output(format!("score_{stride}"), rows, 1, scores));

            outputs.push(make_output(format!("bbox_{stride}"), rows, 4, bboxes));

            if include_keypoints {
                outputs.push(make_output(format!("kps_{stride}"), rows, 10, kps));
            }
        }

        outputs.reverse();
        outputs
    }

    fn decoder() -> ScrfdDecoder {
        ScrfdDecoder::new(ScrfdConfig::default()).unwrap()
    }

    #[test]
    fn test_anchor_generation_count() {
        let anchors = decoder().generate_anchors(128, 128).unwrap();

        assert_eq!(anchors.len(), 672);
    }

    #[test]
    fn test_decode_all_nine_named_heads() {
        let outputs = make_test_outputs(true);

        let detections = decoder().decode(128, 128, &outputs).unwrap();

        assert_eq!(detections.len(), 3);

        for face in &detections {
            assert!(face.landmarks.is_some());
        }
    }

    #[test]
    fn test_bbox_and_landmark_decoding() {
        let outputs = make_test_outputs(true);

        let detections = decoder().decode(128, 128, &outputs).unwrap();

        let face = &detections[0];

        assert_eq!(face.bbox.x1, 48.0);
        assert_eq!(face.bbox.y1, 48.0);
        assert_eq!(face.bbox.x2, 80.0);
        assert_eq!(face.bbox.y2, 80.0);

        let landmarks = face.landmarks.as_ref().unwrap();

        assert_eq!(landmarks.points[0], (64.0, 64.0));
        assert_eq!(landmarks.points[2], (64.0, 64.0));
    }

    #[test]
    fn test_decode_without_keypoints() {
        let outputs = make_test_outputs(false);

        let detections = decoder().decode(128, 128, &outputs).unwrap();

        assert_eq!(detections.len(), 3);

        assert!(detections.iter().all(|face| face.landmarks.is_none()));
    }

    #[test]
    fn test_reject_truncated_score_output() {
        let mut outputs = make_test_outputs(true);

        let score_output = outputs
            .iter_mut()
            .find(|output| output.name == "score_8")
            .unwrap();

        score_output.data.pop();

        let result = decoder().decode(128, 128, &outputs);

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("data length"));
    }

    #[test]
    fn test_reject_missing_bbox_head() {
        let mut outputs = make_test_outputs(true);

        outputs.retain(|output| output.name != "bbox_16");

        let result = decoder().decode(128, 128, &outputs);

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("bbox_16"));
    }

    #[test]
    fn test_reject_partial_keypoint_outputs() {
        let mut outputs = make_test_outputs(true);

        outputs.retain(|output| output.name != "kps_16");

        let result = decoder().decode(128, 128, &outputs);

        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("incomplete keypoint outputs"));
    }

    #[test]
    fn test_reject_duplicate_strides() {
        let config = ScrfdConfig {
            strides: vec![8, 8, 16],
            ..Default::default()
        };

        assert!(ScrfdDecoder::new(config).is_err());
    }
}
