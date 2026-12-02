use anyhow::{anyhow, Result};
use ndarray::Array4;

use crate::inference::types::DetectedFace;
use crate::inference::InferenceEngine;
use crate::processing::nms::non_max_suppression;
use crate::processing::scrfd::{ScrfdConfig, ScrfdDecoder};

pub struct ScrfdDetector {
    engine: InferenceEngine,
    decoder: ScrfdDecoder,
    input_name: String,
    iou_threshold: f32,
    input_size: (usize, usize),
}

impl ScrfdDetector {
    pub fn new(
        model_path: &str,
        input_width: usize,
        input_height: usize,
        iou_threshold: f32,
        score_threshold: f32,
    ) -> Result<Self> {
        if input_width == 0 || input_height == 0 {
            return Err(anyhow!("SCRFD input dimensions must be greater than zero"));
        }

        if !iou_threshold.is_finite() || !(0.0..=1.0).contains(&iou_threshold) {
            return Err(anyhow!("Invalid SCRFD IoU threshold: {iou_threshold}"));
        }

        let engine = InferenceEngine::new(model_path)?;

        let input_names = engine.input_names();

        if input_names.len() != 1 {
            return Err(anyhow!(
                "SCRFD expects exactly one input tensor, \
                 model declares {}: {}",
                input_names.len(),
                input_names.join(", ")
            ));
        }

        let input_name = input_names
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("SCRFD model has no inputs"))?;

        let config = ScrfdConfig {
            score_threshold,
            ..Default::default()
        };

        let decoder = ScrfdDecoder::new(config)?;

        Ok(Self {
            engine,
            decoder,
            input_name,
            iou_threshold,
            input_size: (input_width, input_height),
        })
    }

    pub fn detect(&mut self, input_tensor: Array4<f32>) -> Result<Vec<DetectedFace>> {
        let shape = input_tensor.shape();

        let expected_shape = [1, 3, self.input_size.1, self.input_size.0];

        if shape != expected_shape {
            return Err(anyhow!(
                "Invalid SCRFD input tensor shape: expected {:?}, got {:?}",
                expected_shape,
                shape
            ));
        }

        let raw_outputs = self
            .engine
            .run_inference_named(vec![(self.input_name.clone(), input_tensor.into_dyn())])?;

        let raw_detections =
            self.decoder
                .decode(self.input_size.0, self.input_size.1, &raw_outputs)?;

        if raw_detections.is_empty() {
            return Ok(Vec::new());
        }

        let boxes: Vec<_> = raw_detections
            .iter()
            .map(|detection| detection.bbox.clone())
            .collect();

        let kept_indices = non_max_suppression(&boxes, self.iou_threshold);

        let filtered_detections = kept_indices
            .into_iter()
            .map(|index| raw_detections[index].clone())
            .collect();

        Ok(filtered_detections)
    }

    pub fn input_size(&self) -> (usize, usize) {
        self.input_size
    }
}
